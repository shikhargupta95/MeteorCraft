from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from meteor_align import ha_sky


class HaSkyTests(unittest.TestCase):
    def test_both_ends_and_rotated_source_without_model(self):
        image = np.full((300, 220), 20000, np.uint16)
        image[:53] = 2500
        image[-65:] = 1800
        rng = np.random.default_rng(231)
        y = rng.integers(54, 232, 2200)
        x = rng.integers(0, 220, len(y))
        image[y, x] = 56000
        rgba = np.full((*image.shape, 4), 65535, np.uint16)
        rgba[..., 0] = image
        rgba[149:156, 105:110, 3] = 0
        with patch.object(ha_sky.sky_segment, 'MODEL', Path('unavailable-sky-model.onnx')):
            base = ha_sky.sky_map(np.repeat(image[..., None], 3, axis=2), role='base')
            source = ha_sky.sky_map(np.rot90(rgba), role='ha')
        self.assertEqual(source.dtype, np.float32)
        source = np.rot90(source, -1)
        for field in (base, source):
            self.assertEqual(field[20].max(), 0)
            self.assertEqual(field[-30].max(), 0)
            self.assertEqual(field[120].min(), 1)
        self.assertEqual(source[152, 108], 0)

    def test_bilinear_pixel_centres_and_exterior(self):
        field = np.array([[0, 1], [0, 1]], dtype=np.float32)
        x = np.array([0., .5, 1.5, 2.5, 3., -1., 4., np.nan])
        result = ha_sky.sample_map(field, x, 1.5, (4, 4))
        np.testing.assert_array_equal(result, [0., 0., .5, 1., 1., 0., 0., 0.])


class HaSkyInputTests(unittest.TestCase):
    def test_small_blank_or_unknown_inputs(self):
        with self.assertRaisesRegex(ValueError, '底图或'):
            ha_sky.sky_map(np.zeros((20, 20), np.uint16), role='mask')
        with self.assertRaises(InterruptedError):
            ha_sky.sky_map(np.zeros((20, 20), np.uint16), role='ha', cancelled=lambda: True)
        tiny = np.zeros((8, 8), np.uint16)
        tiny[0] = 5
        np.testing.assert_array_equal(ha_sky.sky_map(tiny, role='ha'), tiny > 0)
        np.testing.assert_array_equal(ha_sky.sky_map(np.zeros((32, 32), np.uint16), role='ha'), 0)

    def test_large_opaque_inputs_are_area_averaged(self):
        image = np.full((1000, 2000), 100, np.uint16)
        image[:, 1000:] = 300
        small = ha_sky._thumbnail(image, None)
        self.assertEqual(small.shape, (480, 960))
        self.assertEqual((small[0, 0], small[0, -1]), (100, 300))

    def test_segmentation_model_adds_ground_only_where_stars_are_missing(self):
        rng = np.random.default_rng(1)
        image = np.full((300, 220), 20000, np.uint16)
        y = rng.integers(0, 200, 4000)
        image[y, rng.integers(0, 220, len(y))] = 56000
        calls = []

        def predict(square):
            calls.append(square.shape)
            return np.zeros((320, 320), np.float32)
        with patch.object(ha_sky.sky_segment, 'MODEL', Path(__file__)), \
             patch('meteor_align.auto_target_sky._predict', side_effect=predict):
            gray = ha_sky.sky_map(image, role='ha')
            colour = ha_sky.sky_map((np.repeat(image[..., None], 3, axis=2) >> 8).astype(np.uint8), role='base')
        self.assertEqual(calls, [(320, 320, 3)] * 8)
        for field in (gray, colour):
            self.assertEqual(field[-20].max(), 0)  # starless and called ground by the model
            self.assertGreater(field[60].mean(), .9)



if __name__ == "__main__":
    unittest.main()
