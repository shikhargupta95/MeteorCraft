"""A colour solve that finds no vignetting at all is run again."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from meteor_align import desktop_stitch

BAD = b'p f2\ni w10 h10 Va1 Vb0 Vc0 Vd0 n"a.tif"\n'
GOOD = b'p f2\ni w10 h10 Va1 Vb-1.5 Vc1.3 Vd-0.6 n"a.tif"\n'


class ColourSolveRetryTests(unittest.TestCase):
    def runs(self, *outputs):
        with tempfile.TemporaryDirectory() as folder:
            result = Path(folder) / 'out.pto'
            native, answers = MagicMock(), iter(outputs)
            native.run.side_effect = lambda *args: result.write_bytes(next(answers))
            desktop_stitch._solve_photometry(native, 'solve-photometry', 'autooptimiser', '-m', '-o', result)
            return native.run.call_count

    def test_retries_only_the_bad_solve_and_gives_up_after_three(self):
        self.assertEqual(self.runs(GOOD), 1)
        self.assertEqual(self.runs(BAD, GOOD), 2)
        self.assertEqual(self.runs(BAD, BAD, BAD), 3)


if __name__ == '__main__':
    unittest.main()
