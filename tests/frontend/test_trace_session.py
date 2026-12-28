"""The flight recorder shows who touched the project document, and on which thread."""
import os
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from meteorcraft_ui import trace
from meteorcraft_ui.application.session import ProjectSession


class SessionTraceTest(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[2]
        quota = Path(os.environ.get("METEORCRAFT_TEST_CACHE_ROOT", root / ".cache" / "trace-data"))
        quota.mkdir(parents=True, exist_ok=True)
        fixture = TemporaryDirectory(prefix="trace-", dir=quota)
        self.addCleanup(fixture.cleanup)
        self.folder = Path(fixture.name)
        env = patch.dict(os.environ, {"METEOR_CONFIG_HOME": str(self.folder / "runtime"),
                                      "METEOR_CACHE_ROOT": str(self.folder / "caches"), "PYTHONIOENCODING": "utf-8"})
        env.start()
        self.addCleanup(env.stop)
        self.session = ProjectSession(root)
        self.addCleanup(self.session.close)
        self.session.create("trace", self.folder)
        self.addCleanup(trace.stop)
        trace.start(self.folder)

    def lines(self, text):
        log = (self.folder / "trace.log").read_text(encoding="utf-8").splitlines()
        return [line for line in log if text in line]

    def test_read_records_caller_thread_and_one_copy(self):
        thread = threading.Thread(target=lambda: self.session.project, name="reader-1")
        thread.start()
        thread.join()
        [read] = self.lines(" session.project ")
        self.assertIn(" reader-1 ", read)
        self.assertRegex(read, r"caller=test_trace_session\.py:\d+ <lambda>")
        self.assertEqual(len(self.lines("begin session.snapshot_copy")), 1)

    def test_edit_snapshot_save_and_history_are_recorded(self):
        self.session.set_panorama_mode("surround")
        self.session.capture_recovery_snapshot()
        self.session.save()
        self.assertTrue(self.session.history_step())
        self.assertTrue(self.lines("session.tracked method=set_panorama_mode"))
        self.assertTrue(self.lines("importing=False"))
        for name in ("edit", "capture_recovery_snapshot", "save", "history_step"):
            self.assertTrue(self.lines("begin session." + name + " "), name)
            self.assertTrue(self.lines("end session.%s failed=False" % name), name)


if __name__ == "__main__":
    unittest.main()
