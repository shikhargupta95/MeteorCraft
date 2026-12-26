"""Display-only composition: reference direction, projection choice and canvas limits."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import tifffile

from meteor_align import local_projection as local
from meteor_align.local_projection import MercatorCanvas, make_local_canvas, reference_up, unit


def pose(yaw=0.):
    """Camera right, up and forward as rows; z is the zenith."""
    a = np.radians(yaw)
    forward = np.array([np.cos(a), np.sin(a), 0.])
    up = np.array([0., 0., 1.])
    return np.array([np.cross(forward, up), up, forward])


def report(**ground):
    base = dict(poses={"a": pose().tolist()}, anchor_id="a", intrinsics=[300., 199.5, 149.5])
    base.update(ground)
    return dict(ground=base, canvas=dict(center_deg=[0., 0.]))


def sky(half_width=20., half_height=10.):
    lon, lat = np.meshgrid(np.linspace(-half_width, half_width, 9), np.linspace(-half_height, half_height, 7))
    return np.c_[lon.ravel() % 360, lat.ravel()]


class ReferenceTests(unittest.TestCase):
    def test_unit_refuses_degenerate_directions(self):
        np.testing.assert_allclose(unit([0, 0, 5]), [0, 0, 1])
        for bad in ([0, 0, 0], [1, 2], [np.nan, 0, 1]):
            with self.assertRaisesRegex(ValueError, "参考方向"):
                unit(bad)

    def test_confirmed_level_reference_wins(self):
        up, note = reference_up(dict(level_reference=dict(kind="fixed_icrs_up", up_vector=[0, 2, 0])), report())
        np.testing.assert_allclose(up, [0, 1, 0])
        self.assertIn("调平", note)
        with self.assertRaisesRegex(ValueError, "相对球面"):
            reference_up(dict(level_reference=dict(kind="fixed_icrs_up", up_vector=[0, 1, 0])),
                         report(coordinate_frame="relative"))

    def test_two_traced_verticals_give_the_up_direction(self):
        # Vertical world lines image as lines converging on the projected zenith.
        lines = [[[100, 250], [100, 50]], [[300, 250], [300, 50]]]
        recipe = dict(level_reference=dict(kind="manual_vertical_lines", source_id="a", lines_px=lines))
        up, note = reference_up(recipe, report())
        np.testing.assert_allclose(up, [0, 0, 1], atol=1e-9)
        self.assertIn("人工", note)
        for changes, text in ((dict(source_id="b"), "缺少地景定位"), (dict(lines_px=lines[:1]), "两条"),
                              (dict(lines_px=[lines[0], lines[0]]), "过近")):
            with self.subTest(text), self.assertRaisesRegex(ValueError, text):
                reference_up(dict(level_reference={**recipe["level_reference"], **changes}), report())

    def test_automatic_surround_centre_and_fallback_to_the_anchor_photo(self):
        accepted = dict(status="accepted", coordinate_frame="relative", up_vector=[1, 0, 0])
        up, _ = reference_up({}, report(coordinate_frame="relative", surround_center=accepted))
        np.testing.assert_allclose(up, [1, 0, 0])
        with self.assertRaisesRegex(ValueError, "不一致"):
            reference_up({}, report(coordinate_frame="other", surround_center=accepted))
        up, note = reference_up({}, report(coordinate_frame="relative",
                                           surround_center=dict(status="insufficient", reason="太少")))
        np.testing.assert_allclose(up, [0, 0, 1])
        self.assertIn("太少", note)
        with self.assertRaisesRegex(ValueError, "缺少参考照片"):
            reference_up({}, report(poses={}))


class CanvasTests(unittest.TestCase):
    def make(self, mode="local", projection="rectilinear", **keywords):
        keywords.setdefault("boundary_sky", sky())
        return make_local_canvas(dict(mode=mode), dict(sources=[]), report(), projection, **keywords)

    def test_requests_outside_the_supported_ranges_are_refused(self):
        for keywords, text in ((dict(projection="globe"), "不支持"), (dict(mode="local", projection="surround"), "局部接片"),
                               (dict(mode="surround", projection="cubemap", width=100), "超出范围"),
                               (dict(roll_deg=50), "超出范围"), (dict(yaw_deg=120), "90")):
            with self.subTest(keywords), self.assertRaisesRegex(ValueError, text):
                self.make(**keywords)
        with self.assertRaisesRegex(ValueError, "环景投影"):
            make_local_canvas(dict(mode="surround", coordinate_frame="relative"), {}, report(), "mercator")

    def test_local_canvas_frames_the_whole_sky_with_a_margin(self):
        for projection in ("rectilinear", "stereographic", "mercator", "cylindrical"):
            with self.subTest(projection):
                canvas, settings = self.make(projection=projection, width=800)
                pixels = canvas.sky_to_pixel_points(sky())
                self.assertTrue(((pixels >= 0) & (pixels <= np.array(canvas.size) - 1)).all())
                self.assertEqual(settings["width"], 800)
                self.assertGreater(canvas.size[0], canvas.size[1])

    def test_auto_picks_a_projection_and_uses_the_long_edge(self):
        canvas, settings = self.make(projection="auto", boundary_sky=sky(10, 40))
        self.assertIn("projection_decision", settings)
        self.assertEqual(max(canvas.size), 1000)

    def test_yaw_turns_the_view_without_resizing_the_window(self):
        level, _ = self.make()
        turned, _ = self.make(yaw_deg=10)
        self.assertEqual(level.size, turned.size)
        self.assertNotAlmostEqual(level.center[0], turned.center[0])
        rolled, _ = self.make(roll_deg=10, pitch_deg=5)
        self.assertNotEqual(rolled.size, level.size)

    def test_impossible_coverage_is_refused_instead_of_cropped(self):
        everywhere = sky(175, 85)
        for projection, coverage, text in (("mercator", everywhere, "展开边界"),
                                           ("stereographic", everywhere, "背面"),
                                           ("rectilinear", sky(120, 10), "发散")):
            with self.subTest(projection), self.assertRaisesRegex(ValueError, text):
                self.make(projection=projection, boundary_sky=coverage)
        with self.assertRaisesRegex(ValueError, "拉伸过大"):
            self.make(projection="cylindrical", boundary_sky=sky(1, 70), width=2400)

    def test_whole_sphere_charts_keep_their_exact_aspect(self):
        for projection, ratio in (("equirectangular", 2), ("cubemap", 1.5), ("fisheye", 1)):
            with self.subTest(projection):
                canvas, settings = self.make("surround", projection, width=601)
                self.assertEqual(canvas.size[0], canvas.size[1] * ratio)
                self.assertEqual(settings["projection"], projection)

    def test_surround_windows_record_the_requested_view(self):
        canvas, settings = self.make("surround", "mercator")
        self.assertTrue(settings["selected_view"])
        self.assertEqual(settings["view_limits_deg"], [150., 110.])
        self.assertEqual(canvas.size[0], 1000)

    def test_without_a_report_centre_the_anchor_forward_axis_is_viewed(self):
        ground = report()
        del ground["canvas"]["center_deg"]
        canvas, _ = make_local_canvas(dict(mode="local"), {}, ground, "rectilinear", boundary_sky=sky())
        self.assertAlmostEqual(canvas.center[0] % 360, 0, places=6)

    def test_mercator_canvas_round_trips_and_leaves_the_poles_undefined(self):
        canvas = MercatorCanvas([30, 0], [-.5, -.5], .005, [200, 200])
        points = np.array([[10., 20.], [150., 170.]])
        np.testing.assert_allclose(canvas.sky_to_pixel_points(canvas.pixel_to_sky_points(points)), points, atol=1e-8)
        self.assertTrue(np.isnan(canvas.sky_to_pixel_points([[0, 90]])).all())
        self.assertEqual(canvas.payload()["projection"], "mercator")


class BoundaryTests(unittest.TestCase):
    def test_sky_ground_and_disabled_sources(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "ground.tif"
            tifffile.imwrite(path, np.zeros((300, 400, 3), np.uint16), photometric="rgb")
            items = [dict(id="a", path=str(path), content_role="ground"),
                     dict(id="off", enabled=False, path="missing")]
            boundary = local.sample_boundaries(dict(sources=items), report())
            self.assertEqual(boundary.shape, (25 * 19, 2))
            model = Mock(image_width_px=400, image_height_px=300)
            model.pixel_to_sky_points.side_effect = lambda points: np.zeros((len(points), 2))
            sky_item = dict(id="s", content_role="sky", path=str(path), astrometry={})
            with patch("meteor_align.relative_panorama.sky_model", return_value=model):
                self.assertEqual(len(local.sample_boundaries(dict(sources=[sky_item]), report())), 25 * 19)
                strict = dict(boundary_icrs_deg=[[1, 2], [3, 4]])
                with patch.object(local, "strict_sky_sampling", return_value=True), \
                        patch("meteor_align.sky_coverage.frame_coverage", return_value=strict):
                    np.testing.assert_array_equal(
                        local.sample_boundaries(dict(sources=[sky_item]), report()), [[1, 2], [3, 4]])
            with self.assertRaisesRegex(ValueError, "没有可渲染"):
                local.sample_boundaries(dict(sources=items[1:]), report())


if __name__ == "__main__":
    unittest.main()
