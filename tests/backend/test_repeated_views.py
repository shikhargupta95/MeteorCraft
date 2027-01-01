"""A panorama set that repeats a few views must be refused right after the rough solve."""
import tempfile
import unittest
from pathlib import Path

from meteor_align import repeated_views


class RepeatedViewsTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.pto = Path(folder.name) / 'rough.pto'

    def check(self, *poses):
        self.pto.write_text(''.join(f'i w4000 h6000 f0 v72 y{y} p0 r{r} n"{n}.tif"\n'
                                    for n, (y, r) in enumerate(poses)), encoding='utf-8')
        repeated_views.check(self.pto, [Path(f'TTL_{n:04d}-99eebfbd.tif') for n in range(len(poses))])

    def test_names_one_photo_of_each_view(self):
        with self.assertRaises(repeated_views.RepeatedViews) as caught:
            self.check(*[(0, 0)] * 3, *[(40, 0)] * 3)
        self.assertIn('TTL_0001, TTL_0004', str(caught.exception))
        self.assertNotIn('99eebfbd', str(caught.exception))
        self.assertEqual(caught.exception.left_out, [0, 2, 3, 5])

    def test_leaves_normal_retaken_and_rotated_sets_alone(self):
        self.check((0, 0), (25, 0), (50, 0))
        self.check((0, 0), (0, 0), (40, 0), (40, 0))  # shot twice
        self.check((0, 0), (0, 90), (40, 0), (40, 90))  # portrait and landscape
        self.check(*[(0, 0)] * 6)  # one view: no list to offer

    def test_a_stitched_panorama_among_the_frames_does_not_widen_the_yardstick(self):
        rows = ['i w10707 h5806 f4 v206 y0 p0 r0 n"pano.tif"', 'i w4000 h6000 f0 v72 y0 p0 r0 n"a.tif"']
        rows += [f'i w4000 h6000 f0 v=1 y{yaw} p0 r0 n"{yaw}.tif"' for yaw in (16, 32, 48, 64, 80)]
        self.pto.write_text('\n'.join(rows), encoding='utf-8')
        self.assertEqual(len(repeated_views.views(self.pto)), 6)  # only the first two look the same way


if __name__ == '__main__':
    unittest.main()
