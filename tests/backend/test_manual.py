from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from meteor_align import manual
from meteor_align.project import binding

SIZE = (200, 100)
GRID = np.array([[x, y] for x in (20, 70, 130, 180) for y in (15, 50, 85)], float)


class FitTests(unittest.TestCase):
    def test_a_shift_is_recovered_with_no_residual(self):
        matrix, metrics = manual.fit_manual(GRID, GRID + 3, SIZE, (220, 120))
        np.testing.assert_allclose(matrix @ [1, 1, 1], [4, 4, 1], atol=1e-6)
        self.assertEqual(12, metrics['point_count'])
        self.assertLess(metrics['leave_one_out_max_px'], 1e-6)

    def test_bad_point_sets_are_refused(self):
        line = np.array([[x, 10 + x * .001] for x in range(10, 190, 20)], float)
        duplicated = np.vstack([GRID[:-1], GRID[0] + 1])
        shuffled = GRID[::-1].copy()
        shuffled[[0, 5]] = shuffled[[5, 0]]
        cases = dict(few=GRID[:5], outside=GRID + 500, duplicate=duplicated, line=line, order=shuffled)
        for name, points in cases.items():
            target = GRID[:len(points)] if name in ('duplicate', 'order') else points
            source = GRID if name == 'order' else points
            target = points if name == 'order' else target
            with self.subTest(name), self.assertRaises(ValueError):
                manual.fit_manual(source, target, SIZE, SIZE)


class AdoptionTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        for name in ('base', 'a', 'b'):
            (folder / name).write_bytes(name.encode())
        sources = [dict(id=name, path=str(folder / name), group_id='g', matrix=[1]) for name in ('a', 'b')]
        self.project = dict(reference=str(folder / 'base'), sources=sources,
                            groups=[dict(id='g', anchor_id='a')])
        self.result = dict(binding=binding(sources[0]['path'], self.project['reference']),
                           matrix=np.eye(3).tolist(), metrics={}, points={})

    def test_confirmed_anchor_invalidates_its_dependants_until_cleared(self):
        first, second = self.project['sources']
        manual.apply_manual(self.project, 'a', self.result)
        self.assertTrue(manual.approved_manual(first, self.project['reference']))
        self.assertNotIn('matrix', second)
        second['matrix'] = [1]
        manual.clear_manual(self.project, 'a')
        self.assertNotIn('matrix', first)
        self.assertNotIn('matrix', second)

    def test_a_result_for_other_inputs_is_refused(self):
        with self.assertRaises(ValueError):
            manual.apply_manual(self.project, 'b', self.result)


if __name__ == '__main__':
    unittest.main()
