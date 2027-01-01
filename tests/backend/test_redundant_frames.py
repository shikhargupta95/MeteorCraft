"""When Enblend refuses a set for too much overlap, only nearly covered photos are left out, and only as needed."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import tifffile

from meteor_align import desktop_stitch

_OVERLAP = b'enblend: excessive image overlap detected'


class RedundantFramesTests(unittest.TestCase):
    def pick(self, lefts, accepted, log=_OVERLAP):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            layers = []
            for number, left in enumerate(lefts):
                layers.append(folder / f'layer-{number:04d}.tif')
                tifffile.imwrite(layers[-1], np.full((40, 80, 4), 65535, np.uint16), photometric='rgb',
                                 extrasamples='unassalpha', description=str(left))
            (folder / 'blend.log').write_bytes(log)

            def run(name, tool, *args):
                kept = [lefts[int(layer[6:10])] for layer in args[args.index('--') + 1:]]
                if not accepted(kept):
                    (folder / f'{name}.log').write_bytes(_OVERLAP)
                    raise ValueError('refused')

            def position(page, axis):
                return int(page.description) if axis == 'X' else 0

            native = SimpleNamespace(folder=folder, run=run, cancelled=lambda: False)
            with patch.object(desktop_stitch, '_position', position):
                return desktop_stitch._redundant_frames(native, layers, ['-o', 'x.tif'])

    def test_drops_one_of_a_repeated_pair_and_keeps_the_ends(self):
        self.assertIn(self.pick([0, 0, 40, 80], lambda kept: len(kept) == len(set(kept))), ([0], [1]))

    def test_other_failures_and_sets_without_spare_photos_are_left_alone(self):
        self.assertEqual(self.pick([0, 0, 40], lambda kept: True, log=b'out of memory'), [])
        self.assertEqual(self.pick([0, 60, 120], lambda kept: False), [])


if __name__ == '__main__':
    unittest.main()
