"""When one photo's nona process fails, the others stop and its error is the one shown."""
import threading
import unittest
from dataclasses import dataclass
from unittest.mock import patch

from meteor_align import desktop_stitch


@dataclass
class FakeNative:
    cancelled: object

    def run(self, stage, *args, progress=None):
        if stage == "remap-0002":
            raise ValueError("nona failed on photo 3")
        for _ in range(200):  # like _Native._command, which looks at `cancelled` while its process runs
            if self.cancelled():
                stopped.append(stage)
                raise InterruptedError("cancelled")
            threading.Event().wait(.01)
        finished.append(stage)


stopped, finished = [], []


class NonaFailureTest(unittest.TestCase):
    def test_first_failure_stops_the_other_processes(self):
        stopped.clear(), finished.clear()
        with patch("meteor_align.performance.workers", return_value=3):
            with self.assertRaisesRegex(ValueError, "photo 3"):
                desktop_stitch._nona_layers(FakeNative(lambda: False), "a.pto", (100, 100), 5, ())
        self.assertEqual(finished, [])
        self.assertIn("remap-0000", stopped)


if __name__ == "__main__":
    unittest.main()
