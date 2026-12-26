"""One camera lens fitted from several frames: recovery, camera identity, and the chart that carries it."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from meteor_align import camera_lens, external_panorama as panorama
from meteor_align.project import signature
from meteor_align.stitch_meteor import chart_pixels
from meteor_align.stitch_stars import camera_rays

SIZE = [6000, 4000]
LENS = [3400., .0002, .0086, -.026, .011]  # focal px, principal point, k1, k2
KEY = ["Maker", "Body", "123", "20mm", 20.0, *SIZE]


def model(lens, orientation):
    focal, cx, cy, k1, k2 = lens
    return dict(size=SIZE, kind="rectilinear", focal=focal, params=[0, 0, 0, 0, cx, cy, k1, k2],
                orientation=np.asarray(orientation).tolist())


def rays(camera, points):
    return camera_rays(points, np.asarray(SIZE, float), camera["kind"], camera["focal"],
                       np.asarray(camera["params"])) @ camera["orientation"]


def photograph(sky, orientation, rng):
    """Star pixels of one exposure, and the poorly constrained lens a single-photo solve might report."""
    chart = dict(kind=0, size=SIZE, scale=LENS[0], pose=orientation, distortion=LENS[3:],
                 center=(np.asarray(SIZE) - 1) / 2 + np.multiply(LENS[1:3], SIZE))
    pixels = chart_pixels(sky, chart)
    inside = np.isfinite(pixels).all(1) & (pixels >= 0).all(1) & (pixels < np.subtract(SIZE, 1)).all(1)
    stars = pixels[inside] + rng.normal(0, .5, (inside.sum(), 2))
    stars = np.r_[stars, rng.uniform(0, SIZE, (60, 2))]
    wrong = [3420., .0002, .0086, .05, -.15]
    central = np.linalg.norm(pixels[inside] - np.asarray(SIZE) / 2, axis=1) < 900
    turn = camera_lens.rotation(rays(model(wrong, np.eye(3)), stars[:inside.sum()][central]), sky[inside][central])
    return model(wrong, turn), stars


class CameraLensTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(11)
        directions = rng.normal(size=(40000, 3))
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        cls.sky = directions[directions[:, 2] > .3][:5000]
        turns = [Rotation.from_euler("yx", [4 * i, i], degrees=True).as_matrix() for i in range(-3, 3)]
        cls.solves = [photograph(cls.sky, turn, rng) for turn in turns]
        cls.truth = turns
        cls.corners = np.array([[0, 0], [5999, 0], [0, 3999], [5999, 3999]], float)

    def corner_error(self, camera, turn):
        angle = np.linalg.norm(rays(camera, self.corners) - rays(model(LENS, turn), self.corners), axis=1)
        return angle.max() * LENS[0]

    def test_recovers_the_lens_that_single_solves_get_wrong_at_the_corners(self):
        self.assertGreater(self.corner_error(self.solves[0][0], self.truth[0]), 40)
        lens = camera_lens.fit_lens(self.solves, self.sky)
        shared = camera_lens.repose(*self.solves[0], lens, self.sky)
        self.assertLess(self.corner_error(shared, self.truth[0]), 1)

    def test_too_few_frames_or_unrelated_stars_give_no_lens(self):
        self.assertIsNone(camera_lens.fit_lens(self.solves[:4], self.sky))
        rng = np.random.default_rng(5)
        noise = [(solved, rng.uniform(0, SIZE, (400, 2))) for solved, _ in self.solves]
        self.assertIsNone(camera_lens.fit_lens(noise, self.sky))

    def test_a_lens_that_does_not_fit_the_image_is_not_applied(self):
        wrong = [LENS[0] * 1.04, 0, 0, .2, 0]
        self.assertIsNone(camera_lens.repose(*self.solves[0], wrong, self.sky))

    def test_cancel_stops_the_fit(self):
        with self.assertRaises(InterruptedError):
            camera_lens.fit_lens(self.solves, self.sky, lambda: True)

    def test_camera_key_needs_a_camera_model_and_focal_length(self):
        with TemporaryDirectory() as folder:
            def key(name, tags, sub):
                path = Path(folder) / f"{name}.jpg"
                exif = Image.Exif()
                exif.update(tags)
                exif[0x8769] = sub
                Image.new("RGB", (8, 6)).save(path, exif=exif)
                return camera_lens.camera_key(path)

            full = {42033: "123", 42036: "20mm", 37386: 20.0}
            self.assertEqual(key("full", {271: "Maker", 272: "Body"}, full), ["Maker", "Body", "123", "20mm", 20.0, 8, 6])
            self.assertNotEqual(key("other-body", {271: "Maker", 272: "Body"}, {**full, 42033: "124"}),
                                key("same", {271: "Maker", 272: "Body"}, full))
            self.assertIsNone(key("no-model", {271: "Maker"}, full))
            self.assertIsNone(key("no-focal", {272: "Body"}, {42036: "20mm"}))
            self.assertIsNone(key("bare", {}, {}))
            self.assertIsNone(camera_lens.camera_key(Path(folder) / "missing.tif"))
            with patch.object(Image, "MAX_IMAGE_PIXELS", 10):
                self.assertIsNone(camera_lens.camera_key(Path(folder) / "full.jpg"))


class CameraChartTest(unittest.TestCase):
    """camera_chart and solve around the fitted lens, with the plate solves replaced by synthetic ones."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(23)
        directions = rng.normal(size=(40000, 3))
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        sky = directions[directions[:, 2] > .3][:5000]
        hip = np.arange(1, len(sky) + 1)
        table = np.column_stack((np.zeros((len(sky), 2)), sky, rng.uniform(1, 5.9, len(sky))))
        cls.catalog = SimpleNamespace(star_table=table, star_catalog_IDs=hip)
        cls.frames = [f"frame-{i}.tif" for i in range(6)]
        cls.turns = {name: Rotation.from_euler("yx", [3 * i, i], degrees=True).as_matrix()
                     for i, name in enumerate(cls.frames)}
        cls.turns["base.tif"] = Rotation.from_euler("yx", [2, 1], degrees=True).as_matrix()
        cls.solved = {name: photograph(sky, turn, rng) for name, turn in cls.turns.items()}

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.base = Path(folder.name) / "base.tif"
        self.base.write_bytes(b"base")
        self.record = dict(flavor="external", size=SIZE, image=str(self.base), image_signature=signature(self.base))
        self.keys = {name: KEY for name in self.turns}
        self.messages = []
        solve = lambda path, cancelled: (*self.solved[Path(path).name], np.arange(8))
        for name, replacement in (("solve_photo", solve), ("engine", lambda: self.catalog),
                                  ("camera_key", lambda path: self.keys.get(Path(path).name))):
            patcher = patch.object(panorama, name, side_effect=replacement)
            patcher.start()
            self.addCleanup(patcher.stop)

    def chart(self):
        return panorama.camera_chart(self.record, self.frames, lambda: False, self.messages.append)

    def solve(self, name, chart):
        self.record["external_chart"] = chart
        return panorama.solve(name, self.record, lambda: False, lambda _: None)

    def test_base_and_frames_of_one_camera_share_the_lens(self):
        chart = self.chart()
        self.assertEqual(chart["lens"]["camera"], KEY)
        self.assertEqual(chart["distortion"], chart["lens"]["params"][3:])
        self.assertEqual(panorama.verified_chart({**self.record, "external_chart": chart}), chart)
        self.assertEqual(len(self.messages), 1)
        model_, quality, _ = self.solve("frame-0.tif", chart)
        self.assertEqual(model_["camera"]["focal"], chart["lens"]["params"][0])
        self.assertLess(quality["holdout_p95_px"], 2)

    def test_a_base_from_another_camera_keeps_its_own_lens_while_frames_share_one(self):
        self.keys["base.tif"] = None
        chart = self.chart()
        self.assertEqual(chart["distortion"], self.solved["base.tif"][0]["params"][6:])
        self.assertNotEqual(chart["distortion"], chart["lens"]["params"][3:])

    def test_a_frame_from_another_camera_keeps_its_own_lens(self):
        chart = self.chart()
        self.keys["frame-0.tif"] = [*KEY[:2], "999", *KEY[3:]]
        model_, _, _ = self.solve("frame-0.tif", chart)
        self.assertEqual(model_["camera"]["focal"], self.solved["frame-0.tif"][0]["focal"])

    def test_no_chart_without_five_frames_of_one_identified_camera(self):
        self.keys = {name: None for name in self.turns}
        self.assertIsNone(self.chart())
        self.keys = {name: [*KEY[:2], str(i % 2), *KEY[3:]] for i, name in enumerate(self.frames)}
        self.assertIsNone(self.chart())
        self.assertEqual(self.messages, [])

    def test_frames_that_do_not_solve_are_left_out_of_the_fit(self):
        solve = panorama.solve_photo.side_effect

        def partly(path, cancelled):
            if Path(path).name in ("frame-1.tif", "frame-2.tif"):
                raise ValueError("no stars")
            return solve(path, cancelled)

        panorama.solve_photo.side_effect = partly
        self.assertIsNone(self.chart())

    def test_an_error_while_fitting_falls_back_instead_of_stopping_the_run(self):
        for error in (ValueError("bad fit"), OSError("unreadable")):
            with patch.object(panorama, "fit_lens", side_effect=error), self.assertLogs(panorama.__name__, "WARNING"):
                self.assertIsNone(self.chart())

    def test_cancel_is_not_swallowed(self):
        panorama.solve_photo.side_effect = InterruptedError("cancelled")
        with self.assertRaises(InterruptedError):
            self.chart()

    def test_a_changed_base_gives_no_chart(self):
        self.base.write_bytes(b"different")
        self.assertIsNone(self.chart())

    def test_saved_charts_with_and_without_a_lens(self):
        chart = self.chart()
        without = {key: value for key, value in chart.items() if key != "lens"}
        self.assertEqual(panorama.verified_chart({**self.record, "external_chart": without}), without)
        model_, _, _ = self.solve("frame-0.tif", without)
        self.assertEqual(model_["camera"]["focal"], self.solved["frame-0.tif"][0]["focal"])
        for bad in (None, {}, dict(camera=KEY), dict(camera=KEY, params=[1, 2]),
                    dict(camera="Body", params=LENS), dict(camera=KEY, params=[-1, 0, 0, 0, 0]),
                    dict(camera=KEY, params=[3400, 0, 0, 2, 0]), dict(camera=KEY, params=[3400, 0, 0, 0, np.nan])):
            with self.subTest(lens=bad):
                self.assertIsNone(panorama.verified_chart({**self.record, "external_chart": {**chart, "lens": bad}}))


if __name__ == "__main__":
    unittest.main()
