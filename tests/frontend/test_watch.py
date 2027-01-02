"""The app is started again only after a native crash, and brings back the project it had open."""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore, QtWidgets

from meteorcraft_ui import reopen, watch

SRC = str(Path(watch.__file__).parents[1])
# Stands in for the app: notes each start, then ends as told.
CHILD = '''
import os, sys, faulthandler
sys.path.insert(0, %r)
log, ends = sys.argv[1], sys.argv[2].split(",")
if os.environ.get("METEORCRAFT_SESSION_FILE"):
    n = len(open(log).read().split()) if os.path.exists(log) else 0
    open(log, "a").write(("reopen" if os.environ.get("METEORCRAFT_REOPEN") else "first") + "\\n")
    end = ends[min(n, len(ends) - 1)]
    if end == "abort":
        faulthandler._sigsegv()
    if end == "fault":
        import ctypes
        ctypes.windll.kernel32.TerminateProcess(ctypes.c_void_p(-1), 0xC0000005)
    raise SystemExit(int(end))
from meteorcraft_ui import watch
raise SystemExit(watch.main())
''' % SRC


@unittest.skipUnless(os.name == "nt", "Windows")
class WatchTests(unittest.TestCase):
    def starts(self, ends):
        with tempfile.TemporaryDirectory() as folder:
            script, log = Path(folder) / "child.py", Path(folder) / "log.txt"
            script.write_text(CHILD, encoding="utf-8")
            environment = {k: v for k, v in os.environ.items() if k not in (watch.SESSION, watch.REOPEN)}
            done = subprocess.run([sys.executable, str(script), str(log), ends], env=environment, timeout=60)
            return done.returncode & 0xFFFFFFFF, log.read_text().split()

    def test_a_native_crash_reopens_once_and_a_normal_exit_ends(self):
        for kind in ("abort", "fault"):
            with self.subTest(kind=kind):
                self.assertEqual(self.starts(kind + ",0"), (0, ["first", "reopen"]))

    def test_errors_and_forced_closes_are_not_reopened(self):
        for code in (0, 1, 7):
            with self.subTest(code=code):
                self.assertEqual(self.starts(str(code)), (code, ["first"]))
        self.assertFalse(watch.native_crash(0xC000013A))
        self.assertTrue(watch.native_crash(-1073741819))

    def test_two_quick_crashes_stop_the_loop(self):
        self.assertEqual(self.starts("fault"), (0xC0000005, ["first", "reopen"]))


class ReopenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.project, self.file = self.folder / "night.mcproj", self.folder / "session.txt"
        self.project.write_bytes(b"project")
        self.file.write_text(f"{self.project}\n7", encoding="utf-8")
        self.rows = []
        self.controller = QtCore.QObject()
        self.controller.busy, self.controller.window = False, Mock()
        self.controller.session = SimpleNamespace(path=self.project)
        self.controller.open_project = Mock(return_value=True)
        self.controller.recovery = Mock()
        self.controller.recovery._start.side_effect = lambda action, callback: callback(self.rows, None) or True

    def make(self, crashed=True):
        with patch.dict(os.environ, {watch.SESSION: str(self.file), **({watch.REOPEN: "1"} if crashed else {})}):
            return reopen.Reopen(self.controller)

    def test_unsaved_changes_are_restored_to_a_new_file(self):
        self.rows = [dict(id="other", pid=7, can_restore=True, source_path=str(self.folder / "other.mcproj")),
                     dict(id="mine", pid=7, can_restore=True, source_path=str(self.project))]
        self.assertTrue(self.make().start())
        snapshot, target = self.controller.recovery.restore.call_args.args
        self.assertEqual((snapshot, target.parent, target.exists()), ("mine", self.folder, False))
        self.controller.open_project.assert_not_called()
        self.controller.window.show_error.assert_called_once()

    def test_a_saved_project_is_opened_again(self):
        self.assertTrue(self.make().start())
        self.controller.open_project.assert_called_once_with(self.project)

    def test_another_sessions_snapshot_does_not_replace_the_saved_project(self):
        self.rows = [dict(id="earlier", pid=6, can_restore=True, source_path=str(self.project))]
        self.assertTrue(self.make().start())
        self.controller.recovery.restore.assert_not_called()
        self.controller.open_project.assert_called_once_with(self.project)

    def test_nothing_to_reopen_without_a_crash_or_a_project(self):
        self.assertFalse(self.make(crashed=False).start())
        self.file.write_text("", encoding="utf-8")
        self.assertFalse(self.make().start())
        self.controller.open_project.assert_not_called()

    def test_the_open_project_is_noted_for_the_next_start(self):
        note = self.make(crashed=False)
        self.controller.session.path = self.folder / "Hα 夜.mcproj"
        note._note()
        self.assertEqual(self.file.read_text(encoding="utf-8"), f"{self.folder / 'Hα 夜.mcproj'}\n{os.getpid()}")


if __name__ == "__main__":
    unittest.main()
