import unittest

import numpy as np

from meteor_align.photometric_field import GRID
from meteor_align.photometric_pipeline import correct_samples


def parameters(gain=0., radial=0., encoding='linear', field=None):
    return dict(exposure_log=[gain] * 3, radial_log=radial, encoding=encoding, field=field)


class CorrectionTests(unittest.TestCase):
    def setUp(self):
        self.rgb = np.full((20, 40, 3), 10000, np.float32)
        y, x = np.mgrid[:20, :40]
        self.coords = np.stack([x, y], -1)

    def correct(self, values, strength=1., **kwargs):
        return correct_samples(self.rgb, self.coords, (40, 20), values, strength, **kwargs)

    def test_gain_field_and_vignette_are_applied(self):
        np.testing.assert_allclose(self.correct(parameters(np.log(2))), 20000, atol=1)
        field = np.full((GRID, GRID, 3), np.log(.5)).tolist()
        np.testing.assert_allclose(self.correct(parameters(field=field)), 5000, atol=1)
        np.testing.assert_allclose(self.correct(parameters(field=field), sky_weight=np.zeros((20, 40))), 10000, atol=1)
        np.testing.assert_allclose(self.correct(parameters(field=field), 0), 10000)
        edged = self.correct(parameters(radial=.5))
        self.assertGreater(edged[0, 0, 0], edged[10, 20, 0])
        np.testing.assert_allclose(self.rgb, 10000)

    def test_encoded_sources_are_scaled_in_linear_light(self):
        for encoding in ('srgb', 'adobe_rgb'):
            with self.subTest(encoding):
                out = self.correct(parameters(np.log(2), encoding=encoding))
                self.assertTrue(10000 < out[0, 0, 0] < 20000)

    def test_strength_outside_zero_to_one_is_refused(self):
        with self.assertRaises(ValueError):
            self.correct(parameters(), 1.5)


if __name__ == '__main__':
    unittest.main()
