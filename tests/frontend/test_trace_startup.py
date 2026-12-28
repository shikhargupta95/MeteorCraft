"""The next start puts a native crash trace and the last recorded events into the software log."""
import faulthandler
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from meteor_align.storage import logs_dir
from meteorcraft_ui import diagnostics


class TraceStartupTest(unittest.TestCase):
    def test_crash_and_last_events_reach_the_software_log_and_a_new_trace_starts(self):
        with TemporaryDirectory() as root, patch.dict(os.environ, {
                "METEOR_CACHE_ROOT": str(Path(root).resolve()),
                "METEOR_CONFIG_HOME": str(Path(root).resolve() / "settings")}):
            logs = logs_dir()
            (logs / "faults.log").write_text("Windows fatal exception: access violation\n", encoding="utf-8")
            (logs / "trace.log").write_text(
                "".join("%d event-%d\n" % (n, n) for n in range(200)), encoding="utf-8")
            enabled = faulthandler.is_enabled()
            with diagnostics.capture_uncaught():
                text = "".join(path.read_text("utf-8") for path in Path(root).rglob("software-*.log"))
                started = (logs / "trace.log").read_text("utf-8")
            if enabled:
                faulthandler.enable()
        self.assertIn("access violation", text)
        self.assertIn("last events before the crash:", text)
        self.assertIn("event-199", text)
        self.assertIn("event-120", text)
        self.assertNotIn("event-119\n", text)
        self.assertIn(" start pid=", started)


if __name__ == "__main__":
    unittest.main()
