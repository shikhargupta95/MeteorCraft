"""Automatic surround orientation and the full-coverage canvas on a synthetic relative project."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile

from meteor_align import surround_projection as surround
from meteor_align.ground_camera import rays as camera_rays
from meteor_align.local_projection import make_local_canvas

WIDTH, HEIGHT = 480, 320


def pose(yaw, pitch):
    """Camera axes (right, up, forward) as rows, in a world whose z axis is the zenith."""
    yaw, pitch = np.radians([yaw, pitch])
    forward = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])
    right = np.array([np.sin(yaw), -np.cos(yaw), 0.])
    return np.array([right, np.cross(right, forward), forward])


POSES = {**{f"s{i}": pose(i * 60, 0) for i in range(6)}, "zenith": pose(0, 90)}


def geometry(poses=POSES):
    lists = {name: value.tolist() for name, value in poses.items()}
    return dict(coordinate_frame="relative", source_size=[WIDTH, HEIGHT], intrinsics=[240., 239.5, 159.5],
                sky_poses=lists, poses=lists, anchor_id="s0")


def probabilities(folder, ground):
    """Sky above the horizon and ground below it, as each camera sees them."""
    y, x = np.mgrid[:320, :320]
    points = np.c_[(x.ravel() + .5) * WIDTH / 320 - .5, (y.ravel() + .5) * HEIGHT / 320 - .5]
    for name in ground["poses"]:
        world = camera_rays(points, ground, name) @ np.asarray(ground["poses"][name])
        np.save(folder / (name + "-prob.npy"), (world[:, 2] > 0).astype(np.float32).reshape(320, 320))


class CenterTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.ground = geometry()
        probabilities(self.folder, self.ground)
        self.project = dict(sources=[dict(id=name) for name in POSES])

    def estimate(self, ground=None, cancelled=lambda: False, **keywords):
        return surround.estimate_center(self.project, ground or self.ground, self.folder, cancelled, **keywords)

    def test_picks_the_zenith_from_classified_located_regions(self):
        result = self.estimate()
        self.assertEqual(result["status"], "accepted", result.get("reason"))
        self.assertGreater(result["up_vector"][2], np.cos(np.radians(15)))
        self.assertGreaterEqual(sum(count >= 12 for count in result["ground_sectors"]), 7)
        self.assertEqual(result["coordinate_frame"], "relative")

    def test_missing_poses_or_coverage_are_insufficient(self):
        self.assertIn("缺少可信", self.estimate(dict(self.ground, sky_poses={}))["reason"])
        only = {"zenith": self.ground["poses"]["zenith"]}
        self.assertIn("覆盖不足", self.estimate(dict(self.ground, sky_poses=only, poses=only))["reason"])

    def test_cancelling_stops_both_the_evidence_pass_and_the_search(self):
        with self.assertRaises(InterruptedError):
            self.estimate(cancelled=lambda: True)
        calls = []

        def later():
            calls.append(1)
            return len(calls) > len(POSES)

        with self.assertRaises(InterruptedError):
            self.estimate(cancelled=later)

    def regions(self, sky, ground, interior=None):
        def evidence(directions):
            return dict(sky=sky(directions), ground=ground(directions),
                        interior_sky=(interior or sky)(directions))
        return self.estimate(evidence=evidence)

    def test_evidence_without_a_surrounding_horizon_is_not_accepted(self):
        result = self.regions(lambda d: d[:, 2] > 0, lambda d: (d[:, 2] <= 0) & (d[:, 0] > 0))
        self.assertIn("地景未同时得到支持", result["reason"])

    def test_several_equally_good_directions_are_ambiguous(self):
        half = np.radians(35)
        first, second = (np.array([x, 0, np.cos(half)]) for x in (np.sin(half), -np.sin(half)))

        def two_caps(d):
            return (d @ first > np.cos(np.radians(32))) | (d @ second > np.cos(np.radians(32)))

        result = self.regions(two_caps, lambda d: (d[:, 2] < 0) & ~two_caps(d))
        self.assertIn("多个明显不同方向", result["reason"])

    def test_a_hole_at_the_chosen_centre_is_refused(self):
        result = self.regions(lambda d: d[:, 2] > 0, lambda d: d[:, 2] <= 0,
                              interior=lambda d: np.zeros(len(d), bool))
        self.assertIn("构图中心", result["reason"])
        self.assertEqual(result["center_safe_probe_count"], 0)

    def test_tangent_right_needs_an_independent_camera_axis(self):
        tangent = surround._tangent_right(np.array([1., 0, 0]), np.eye(3))
        self.assertAlmostEqual(tangent @ [1, 0, 0], 0)
        self.assertAlmostEqual(np.linalg.norm(tangent), 1)
        with self.assertRaisesRegex(ValueError, "构图方向"):
            surround._tangent_right(np.array([1., 0, 0]), np.tile([1., 0, 0], (3, 1)))


class SurroundCanvasTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        photo = folder / "photo.tif"
        tifffile.imwrite(photo, np.zeros((HEIGHT, WIDTH, 3), np.uint16), photometric="rgb")
        self.ground = geometry()
        self.ground["surround_center"] = dict(status="accepted", coordinate_frame="relative", up_vector=[0, 0, 1])
        self.project = dict(sources=[dict(id=name, path=str(photo), content_role="mixed") for name in POSES]
                            + [dict(id="off", enabled=False, path="missing")])
        self.recipe = dict(mode="surround", coordinate_frame="relative")
        self.report = dict(ground=self.ground)

    def canvas(self, width=600, **keywords):
        return make_local_canvas(self.recipe, self.project, self.report, "auto", width=width, **keywords)

    def test_every_photograph_boundary_lands_inside_the_square_canvas(self):
        canvas, settings = self.canvas()
        self.assertEqual(settings["projection"], "surround")
        self.assertEqual(canvas.size, [600, 600])
        self.assertEqual(canvas.coordinate_frame, "relative")
        x = np.linspace(-.5, WIDTH - .5, 40)
        border = np.r_[np.c_[x, x * 0 - .5], np.c_[x, x * 0 + HEIGHT - .5]]
        for name in POSES:
            world = camera_rays(border, self.ground, name) @ POSES[name]
            sky = np.c_[np.degrees(np.arctan2(world[:, 1], world[:, 0])) % 360, np.degrees(np.arcsin(world[:, 2]))]
            pixels = canvas.sky_to_pixel_points(sky)
            self.assertTrue(((pixels >= -.5) & (pixels <= 599.5)).all(), name)
        self.assertGreater(settings["horizontal_fov_deg"], 200)

    def test_roll_and_pitch_tilt_the_reference_direction(self):
        _, level = self.canvas()
        _, tilted = self.canvas(pitch_deg=5, roll_deg=3)
        angle = np.degrees(np.arccos(np.dot(level["up_vector"], tilted["up_vector"])))
        self.assertAlmostEqual(angle, np.hypot(5, 3), delta=.2)
        # An anchor looking straight up leaves its right axis parallel to up; another tangent is used.
        self.ground["anchor_id"] = "s0"
        self.ground["surround_center"]["up_vector"] = POSES["s0"][0].tolist()
        with self.assertRaisesRegex(ValueError, "背点"):
            self.canvas()

    def test_nothing_to_project_is_an_error(self):
        self.project["sources"] = [dict(id="off", enabled=False, path="missing")]
        with self.assertRaisesRegex(ValueError, "边界"):
            self.canvas()


if __name__ == "__main__":
    unittest.main()
