"""Hugin tools are told how many threads fit in memory, and running out is reported in plain words."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from meteor_align import desktop_stitch as stitch
from meteor_align import performance


class LowMemoryStitch(unittest.TestCase):
    def test_threads_are_limited_only_when_memory_is_short(self):
        with patch.object(performance, "machine_limits", return_value=(32, 32)):
            self.assertIsNone(stitch._threads_that_fit())
        with patch.object(performance, "machine_limits", return_value=(4, 3)):
            self.assertEqual(stitch._threads_that_fit(), 3)

    def test_bad_allocation_is_reported_as_low_memory(self):
        class Failed:
            returncode = 1

            def __init__(self, command, stderr, **kw):
                stderr.write(b"caught exception: bad allocation\n")
                stderr.flush()

            def communicate(self, *a, **k):
                return None, None

            def poll(self):
                return 1

        with TemporaryDirectory() as folder, patch.object(stitch.subprocess, "Popen", Failed), \
                patch.object(stitch, "_WindowsJob", side_effect=lambda: stitch.nullcontext()), \
                patch.object(stitch, "tool", return_value="hugin_executor"), \
                patch.object(stitch, "tool_encoding", return_value="utf-8"):
            native = stitch._Native(Path(folder), lambda: False)
            with self.assertRaisesRegex(ValueError, "内存不足"):
                native._command("solve", "hugin_executor", (), None, None, None)


if __name__ == "__main__":
    unittest.main()
