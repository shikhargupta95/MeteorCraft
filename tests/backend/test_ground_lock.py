"""Turning cameras back by the sky's motion, and refusing when capture times cannot be trusted."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile

from meteor_align import ground_lock


class GroundLockTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def test_poses_turn_about_the_recorded_axis_and_follow_a_rotated_panorama(self):
        source = self.folder / 'a.pto'
        source.write_text('p f2 w100 h50 v180\n'
                          'i w40 h60 f0 v72 r1 p5 y-20 n"a.tif"\ni w40 h60 f0 v=0 r-2 p8 y30 n"b.tif"\n')
        ground = dict(axis=[0., 1., 0.], angles=[0., .1])  # the first camera's own down axis
        turned = ground_lock._poses(ground_lock.turned_project(source, self.folder / 'b.pto', ground))
        before = ground_lock._poses(source)
        np.testing.assert_allclose(turned[0], before[0], atol=1e-8)
        axis = before[0] @ np.array([0., 1., 0.])
        np.testing.assert_allclose(turned[1], ground_lock._turn(axis, .1) @ before[1], atol=1e-8)

    def test_missing_or_identical_capture_times_are_refused(self):
        paths = [self.folder / f'{n}.tif' for n in range(2)]
        for path in paths:
            tifffile.imwrite(path, np.zeros((4, 4, 3), np.uint8), photometric='rgb')
        self.assertIsNone(ground_lock.capture_seconds(paths))


if __name__ == '__main__':
    unittest.main()
