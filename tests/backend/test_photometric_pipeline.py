import unittest

import numpy as np

from meteor_align.photometric_field import GRID
from meteor_align.photometric_pipeline import _native_source_guard, apply, correct_samples


def parameters(gain=0., radial=0., encoding='linear', field=None, **extra):
    return dict(exposure_log=[gain] * 3, radial_log=radial, encoding=encoding, field=field, **extra)


class CorrectionTests(unittest.TestCase):
    def setUp(self):
        self.data = np.full((200, 40, 3), 10000, np.uint16)

    def test_gain_field_and_vignette_are_applied_across_row_blocks(self):
        doubled = apply(self.data, parameters(np.log(2)))
        np.testing.assert_allclose(doubled, 20000, atol=1)
        field = np.full((GRID, GRID, 3), np.log(.5)).tolist()
        np.testing.assert_allclose(apply(self.data, parameters(field=field)), 5000, atol=1)
        np.testing.assert_allclose(apply(self.data, parameters(field=field), .0), 10000, atol=0)
        edged = apply(self.data, parameters(radial=.5))
        self.assertGreater(int(edged[0, 0, 0]), int(edged[100, 20, 0]))

    def test_encoded_sources_are_scaled_in_linear_light(self):
        for encoding in ('srgb', 'adobe_rgb'):
            with self.subTest(encoding):
                out = apply(self.data, parameters(np.log(2), encoding=encoding))
                self.assertTrue(10000 < int(out[0, 0, 0]) < 20000)

    def test_strength_outside_zero_to_one_is_refused(self):
        with self.assertRaises(ValueError):
            correct_samples(self.data.astype(np.float32), None, (40, 200), parameters(), 1.5)


class NativeGuardTests(unittest.TestCase):
    """Without a sky mask the guard also checks every mixed terrain weighting."""

    def guard(self, data, values, ground=(0, 0, 0), sky=(0, 0, 0)):
        return _native_source_guard(data, values, 1., sky, ground)

    def test_a_gentle_correction_passes(self):
        data = np.full((150, 64, 3), 10000, np.uint16)
        report = self.guard(data, parameters(.1))
        self.assertEqual((True, 150 * 64), (report['passed'], report['source_pixels']))

    def test_clipping_and_edge_damage_are_rejected(self):
        bright = np.full((150, 64, 3), 60000, np.uint16)
        self.assertGreater(self.guard(bright, parameters(.5))['high_clipped'], 0)
        faint = np.full((150, 64, 3), 1, np.uint16)
        report = self.guard(faint, parameters(-1., residual_to_offsets=True), ground=(-.2,) * 3, sky=(-.2,) * 3)
        self.assertEqual((False, True), (report['passed'], report['dark_clipped'] > 0))
        stripes = np.full((150, 64, 3), 2000, np.uint16)
        stripes[:, ::2] = 20000
        report = self.guard(stripes, parameters(np.log(1.5)))
        self.assertEqual((False, True), (report['passed'], report['detail_regressions'] > 0))


if __name__ == '__main__':
    unittest.main()
