from types import SimpleNamespace
import unittest

import numpy as np

from meteor_align import panorama


class SourcePixelTests(unittest.TestCase):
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
