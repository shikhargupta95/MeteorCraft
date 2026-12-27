"""The stitch solve must keep the focal length the camera recorded (a drifted lens bends the sphere)."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from meteor_align import camera_lens, desktop_stitch

INITIAL = (b'p f2 w3000 h1500 v360\n'
           b'i w4016 h6016 f0 v77.37 a0 b0 c0 d0 e0 y0 r0 p0 n"a.tif"\n'
           b'i w4016 h6016 f0 v=0 a=0 b=0 c=0 d=0 e=0 y0 r0 p0 n"b.tif"\n')
SEED = (b'p f2 w6836 h3858 v202\n'
        b'i w4016 h6016 f0 v66.54 a0 b0.095 c0 d12.3 e-89.5 Eev-7.3 r-2.2 p-0.2 y55 Va1 n"a.tif"\n'
        b'i w4016 h6016 f0 v=0 a=0 b=0 c=0 d=0 e=0 Eev-7.3 r-1.5 p0.1 y35 Va=0 n"b.tif"\n'
        b'v v0\nv r0\nv p0\nv b0\nv d0\nv e0\nv r1\nv p1\nv y1\nv \n'
        b'c n0 N1 x1 y2 X3 Y4 t0\n'
        b'#hugin_optimizerMasterSwitch 1\n')


class Native:
    def __init__(self, folder, free, held):
        self.folder, self.rms, self.stages = folder, {'free-lens-error': free, 'held-lens': held}, []

    def run(self, stage, executable, *args):
        self.stages.append(stage)
        args = list(args)
        (self.folder / f'{stage}.log').write_bytes(
            b'after 0 iteration(s): 99.0 units\nafter 5 iteration(s): %f units\n' % self.rms[stage])
        output = Path(args[args.index('-o') + 1])
        self.sources = {**getattr(self, 'sources', {}), stage: Path(args[-1]).read_bytes()}
        output.write_bytes(Path(args[-1]).read_bytes())


class HeldFocalTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.initial, self.seed = self.folder / 'vertical.pto', self.folder / 'seed-geometry.pto'
        self.initial.write_bytes(INITIAL)
        self.seed.write_bytes(SEED)

    def hold(self, free, held, key=('make', 'body', 'serial', 'lens', 15.0)):
        native = Native(self.folder, free, held)
        with patch.object(camera_lens, 'camera_key', return_value=key), \
                patch.object(desktop_stitch, '_validate_alignment'):
            result = desktop_stitch._hold_camera_focal(native, [Path('a.tif'), Path('b.tif')], self.initial, self.seed)
        return native, result

    def test_holds_the_recorded_focal_length_and_frees_only_distortion_and_pose(self):
        native, result = self.hold(10., 14.)
        self.assertEqual(result, self.folder / 'held-lens.pto')
        # The preset would override the variable lines while solving; the saved geometry gets it back.
        self.assertTrue(native.sources['held-lens'].endswith(b'#hugin_optimizerMasterSwitch 0\n'))
        self.assertIn(b'#hugin_optimizerMasterSwitch 1', result.read_bytes())
        lines = result.read_bytes().splitlines()
        owner, linked = [line for line in lines if line.startswith(b'i ')]
        for term in (b' v77.37 ', b' a0 ', b' b0 ', b' d0 ', b' e0 ', b' Eev-7.3 ', b' y55 '):
            self.assertIn(term, owner)
        self.assertEqual(linked, SEED.splitlines()[2])
        self.assertEqual([line for line in lines if line.startswith(b'v')],
                         [b'v r0', b'v p0', b'v r1', b'v p1', b'v y1', b'v a0', b'v b0', b'v c0', b'v'])
        self.assertLess(lines.index(b'v'), lines.index(b'c n0 N1 x1 y2 X3 Y4 t0'))

    def test_keeps_the_free_solve_when_holding_fits_the_control_points_much_worse(self):
        _, result = self.hold(10., 25.)
        self.assertEqual(result, self.seed)

    def test_leaves_photos_without_camera_data_alone(self):
        native, result = self.hold(10., 14., key=None)
        self.assertEqual((result, native.stages), (self.seed, []))

    def test_solve_holds_the_focal_length_only_when_asked(self):
        prepared = type('P', (), {'geometry': None})()
        for asked in (False, True):
            with patch.object(desktop_stitch, '_hold_camera_focal', return_value=self.seed) as hold, \
                    patch.object(desktop_stitch, '_validate_alignment'), \
                    patch.object(desktop_stitch, '_PRESET', desktop_stitch._PRESET), \
                    self.assertRaises(Exception):
                desktop_stitch._solve_prepared(MagicMock(folder=self.folder), [], self.initial, prepared,
                                               lambda _: None, lambda: None, asked)
            self.assertEqual(hold.called, asked)


if __name__ == '__main__':
    unittest.main()
