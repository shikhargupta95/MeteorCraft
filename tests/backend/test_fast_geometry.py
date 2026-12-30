"""The fast camera solve must recover a known geometry and step aside for anything it does not model."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

from meteor_align import desktop_stitch, fast_geometry

SIZE = (4000, 6000)
LENS = np.array([72., 0., .03, 0., 40., -25.])  # v a b c d e
POSES = np.radians([[0, 0, 0], [20, 2, -1], [40, -3, 2], [2, 25, 1]])


def _project(rays):
    half = min(SIZE) / 2
    q = rays[:, :2] / rays[:, 2:] * fast_geometry._focal(LENS, SIZE) / half
    r = np.linalg.norm(q, axis=1)
    _, a, b, c, d, e = LENS
    q *= (a * r**3 + b * r**2 + c * r + 1 - a - b - c)[:, None] * half
    return q + [SIZE[0] / 2 - .5 + d, SIZE[1] / 2 - .5 + e]


def _controls():
    """Exact correspondences: random sky directions seen by two photos at once."""
    directions = np.random.default_rng(1).normal(size=(40000, 3))
    directions /= np.linalg.norm(directions, axis=1)[:, None]
    turns = fast_geometry._rotations(POSES)
    seen = []
    for turn in turns:
        ray = directions @ turn
        xy = _project(ray)
        seen.append(np.where((ray[:, 2:] > .3) & (xy >= 0) & (xy < SIZE), xy, np.nan))
    rows = []
    for i in range(len(POSES)):
        for j in range(i + 1, len(POSES)):
            both = np.flatnonzero(np.isfinite(seen[i] + seen[j]).all(axis=1))[:200]
            rows += [f'c n{i} N{j} x{x:.6f} y{y:.6f} X{u:.6f} Y{v:.6f} t0'
                     for (x, y), (u, v) in zip(seen[i][both], seen[j][both])]
    return rows


def _pto(folder):
    rows = ['p f2 w3000 h1500 v360']
    rows.append(f'i w4000 h6000 f0 v78 Ra0 a0 b0 c0 d0 e0 g0 t0 r0 p0 y0 TrX0 TrY0 TrZ0 n"0.tif"')
    rows += ['i w4000 h6000 f0 v=0 Ra=0 a=0 b=0 c=0 d=0 e=0 g=0 t=0 r0 p0 y0 n"%d.tif"' % i
             for i in range(1, len(POSES))]
    rows += ['v Ra0', 'v', *_controls(), '#hugin_optimizerMasterSwitch 1']
    path = folder / 'vertical.pto'
    path.write_text('\n'.join(rows) + '\n', encoding='utf-8')
    return path


@patch.object(fast_geometry, '_MINIMUM_WORK', 100)
class FastGeometryTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.project, self.output = _pto(self.folder), self.folder / 'out.pto'

    def test_recovers_poses_and_lens_and_names_hugins_variables(self):
        self.assertTrue(fast_geometry.solve(self.project, self.output))
        rows = self.output.read_text(encoding='utf-8').splitlines()
        images = [row for row in rows if row.startswith('i ')]
        solved = [[fast_geometry._value(row, key) for key in 'ypr'] for row in images]
        np.testing.assert_allclose(solved, np.degrees(POSES), atol=.01)
        np.testing.assert_allclose([fast_geometry._value(images[0], key) for key in 'vbde'],
                                   LENS[[0, 2, 4, 5]], atol=.05)
        self.assertIn('v r0', rows)
        self.assertNotIn('v y0', rows)
        self.assertIn('v y3', rows)
        self.assertNotIn('v Ra0', rows)

    def test_leaves_small_translated_and_disconnected_sets_to_hugin(self):
        with patch.object(fast_geometry, '_MINIMUM_WORK', 10**9):
            self.assertFalse(fast_geometry.solve(self.project, self.output))
        text = self.project.read_text(encoding='utf-8')
        for changed in (text.replace('TrX0', 'TrX0.2'),
                        '\n'.join(row for row in text.splitlines() if ' N3 ' not in row)):
            self.project.write_text(changed, encoding='utf-8')
            self.assertFalse(fast_geometry.solve(self.project, self.output))
        self.assertFalse(fast_geometry.solve(self.folder / 'missing.pto', self.output))
        self.assertFalse(self.output.exists())

    def test_camera_solve_polishes_the_fast_start_and_falls_back_when_that_fails(self):
        seed = self.folder / 'seed-geometry.pto'
        calls = []

        def run(stage, executable, *args):
            calls.append(args[0])
            if args[0] == '-n':
                self.assertIn(b'#hugin_optimizerMasterSwitch 0', Path(args[-1]).read_bytes())
            seed.write_bytes(Path(args[-1]).read_bytes())

        native = MagicMock(folder=self.folder)
        native.run.side_effect = run
        desktop_stitch._seed_geometry(native, self.project, seed, lambda: None)
        self.assertEqual(calls, ['-n'])
        self.assertIn(b'#hugin_optimizerMasterSwitch 1', seed.read_bytes())

        native.run.side_effect = [ValueError('polish failed'), None]
        native.run.reset_mock()
        desktop_stitch._seed_geometry(native, self.project, seed, lambda: None)
        self.assertEqual([call.args[2] for call in native.run.call_args_list], ['-n', '-a'])


if __name__ == '__main__':
    unittest.main()
