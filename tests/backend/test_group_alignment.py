"""Frames map to the shared base directly or through their group's anchor frame."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from meteor_align import calibration
from meteor_align.project import binding


def shift(x):
    return np.array([[1, 0, x], [0, 1, 0], [0, 0, 1.]])


class GroupAlignmentTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.paths = {}
        for name in ('base', 'anchor', 'a', 'b'):
            path = Path(temp.name) / name
            path.write_bytes(name.encode())
            self.paths[name] = str(path)
        source = lambda name, **extra: dict(id=name, path=self.paths[name], **extra)
        self.project = dict(reference=self.paths['base'], groups=[dict(id='g', anchor_id='anchor')],
                            sources=[source('anchor', group_id='g'), source('a', group_id='g'), source('b')])
        self.errors = {}
        self.calls = []

        def align(a, b):
            name = Path(a).name
            self.calls.append((name, Path(b).name))
            return shift(dict(anchor=10, a=1, b=5)[name]), dict(holdout_p95_px=self.errors.get(name, 1.))
        target = patch.object(calibration, 'align', side_effect=align)
        target.start()
        self.addCleanup(target.stop)

    def test_direct_and_through_the_anchor(self):
        solver = calibration.GroupAlignment(self.project)
        direct = solver.solve(self.project['sources'][2])
        self.assertEqual((direct['matrix'][0][2], direct['calibration']['mode']), (5, 'direct'))
        first = solver.solve(self.project['sources'][1])
        solver.solve(self.project['sources'][1])
        self.assertEqual((first['matrix'][0][2], first['calibration']['anchor_id']), (11, 'anchor'))
        self.assertEqual(self.calls.count(('anchor', 'base')), 1)
        same, metrics = solver.pair(self.paths['a'], self.paths['a'])
        np.testing.assert_array_equal(same, np.eye(3))

    def test_reviewed_manual_alignments_are_reused(self):
        anchor = self.project['sources'][0]
        anchor.update(matrix=shift(100).tolist(), metrics={}, calibration=dict(mode='manual', approved=True), status='ok',
                      binding=binding(anchor['path'], self.project['reference']))
        solver = calibration.GroupAlignment(self.project)
        self.assertEqual(solver.solve(anchor)['matrix'][0][2], 100)
        self.assertEqual(solver.solve(self.project['sources'][1])['matrix'][0][2], 101)
        self.assertEqual(self.calls, [('a', 'anchor')])

    def test_a_poor_anchor_fails_every_member_and_bad_fits_are_refused(self):
        self.errors = dict(anchor=9.)
        solver = calibration.GroupAlignment(self.project)
        for _ in range(2):
            with self.assertRaisesRegex(ValueError, '匹配失败'):
                solver.solve(self.project['sources'][1])
        self.assertEqual(len(self.calls), 1)
        self.errors = dict(a=9.)
        with self.assertRaisesRegex(ValueError, '误差较大'):
            calibration.GroupAlignment(self.project).solve(self.project['sources'][1])
        with patch.object(calibration, 'align', return_value=(np.zeros((3, 3)), dict(holdout_p95_px=0))), \
             self.assertRaisesRegex(ValueError, '映射无效'):
            calibration.GroupAlignment(self.project).solve(self.project['sources'][1])


if __name__ == '__main__':
    unittest.main()
