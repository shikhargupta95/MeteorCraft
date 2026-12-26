from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from meteor_align import panorama


def cover(ra, dec, radius=5):
    boundary = [[ra - radius, dec], [ra + radius, dec], [ra, dec - radius], [ra, min(89, dec + radius)]]
    return dict(center_icrs_deg=[ra, dec], boundary_icrs_deg=boundary)


class CanvasTests(unittest.TestCase):
    def build(self, *covers, width=256):
        with patch.object(panorama, 'require_sky'), \
                patch.object(panorama, 'frame_coverage', side_effect=list(covers)):
            return panorama.make_canvas([{}] * len(covers), width)

    def test_canvas_contains_every_covered_point(self):
        covers = [cover(100, 20), cover(130, 30)]
        canvas = self.build(*covers)
        points = canvas.sky_to_pixel_points(np.concatenate([c['boundary_icrs_deg'] for c in covers]))
        self.assertTrue((points >= 0).all() and (points < canvas.size).all())
        np.testing.assert_allclose(canvas.pixel_to_sky_points(points[:1]), [[95, 20]], atol=1e-6)

    def test_a_dense_cluster_does_not_drag_the_centre_off_an_outlier(self):
        covers = [cover(0, 0)] * 8 + [cover(120, 0)]
        canvas = self.build(*covers)
        self.assertTrue(50 < canvas.center[0] < 70, canvas.center)

    def test_impossible_canvases_are_refused(self):
        for arguments in ([], [dict(center_icrs_deg=[0, 0], boundary_icrs_deg=[])],
                          [cover(0, 0), cover(180, 0)], [cover(0, 0), cover(120, 0), cover(240, 0)]):
            with self.subTest(arguments), self.assertRaises(ValueError):
                self.build(*arguments)
        with self.assertRaises(ValueError):
            self.build(cover(0, 0), width=100)
        with self.assertRaises(ValueError):
            self.build(dict(center_icrs_deg=[0, 0], boundary_icrs_deg=[[0, -89], [1, -89], [0, 89], [1, 89]]),
                       width=6000)

    def test_only_the_front_hemisphere_of_an_ordinary_lens_is_sampled(self):
        model = SimpleNamespace(camera_calibration_profile=SimpleNamespace(base_projection_type='rectilinear'),
                                image_width_px=11, image_height_px=11,
                                pixel_to_sky=lambda x, y: (10, 0),
                                sky_to_pixel_points=lambda sky: np.ones((len(sky), 2)))
        pixels = panorama.source_pixels(model, np.array([[10, 0], [190, 0]]))
        self.assertEqual([1, 1], pixels[0].tolist())
        self.assertTrue(np.isnan(pixels[1]).all())
        model.camera_calibration_profile.base_projection_type = 'fisheye'
        with self.assertRaises(ValueError):
            panorama.source_pixels(model, np.array([[10, 0]]))
        model.coordinate_frame = 'LOCAL'
        self.assertEqual((1, 2), panorama.source_pixels(model, np.array([[10, 0]])).shape)


if __name__ == '__main__':
    unittest.main()
