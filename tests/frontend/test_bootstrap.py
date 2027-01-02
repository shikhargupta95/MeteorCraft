"""Launcher configuration: interpreter choice, storage locations and startup failures."""
from contextlib import nullcontext
import io
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from meteor_align import storage
from meteorcraft_ui import app, bootstrap, diagnostics
from meteorcraft_ui.application import session as session_module
from meteorcraft_ui.ui import language
from tests.tempcache import cache_root


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory(dir=cache_root())
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name).resolve()
        (self.folder / "meteor_align").mkdir()
        (self.folder / "meteor_align" / "project.py").write_bytes(b"")
        self.python = self.folder / "python.exe"
        self.python.write_bytes(b"")
        self.config = self.folder / "local.json"
        self.stderr = io.StringIO()
        self.sys = SimpleNamespace(executable=str(self.python), version_info=(3, 10, 0), version="3.10.0 test",
                                   argv=["launch.py", "--check"], stderr=self.stderr, dont_write_bytecode=False)
        environment = patch.dict(os.environ, {"LOCALAPPDATA": str(self.folder / "local")})
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop("METEOR_LANG", None)
        self.session = Mock()
        self.patches = dict(
            sys=patch.object(bootstrap, "sys", self.sys),
            session=patch.object(session_module, "ProjectSession", return_value=self.session),
            run=patch.object(app, "run", return_value=7),
            record=patch.object(diagnostics, "record"),
            capture=patch.object(diagnostics, "capture_uncaught", nullcontext),
            logging=patch.object(storage, "install_logging"),
            language=patch.object(language, "first_run_language"),
            installed=patch.object(bootstrap, "installed_runtime", return_value=False),
        )
        self.mocks = {}
        for name, patcher in self.patches.items():
            self.mocks[name] = patcher.start()
            self.addCleanup(patcher.stop)

    def start(self, *extra, config=None):
        values = {"backend_root": str(self.folder), "python_executable": "python.exe"} if config is None else config
        self.config.write_text(json.dumps(values), "utf-8")
        return bootstrap.main(["--config", str(self.config), *extra])

    def assert_fails(self, message, *extra, **kwargs):
        self.stderr.seek(0)
        self.stderr.truncate()
        self.assertEqual(self.start(*extra, **kwargs), 1)
        self.assertIn(message, self.stderr.getvalue())

    def test_check_reports_runtime_without_opening_a_window(self):
        with patch("builtins.print") as printed:
            self.assertEqual(self.start("--check"), 0)
        report = json.loads(printed.call_args.args[0])
        self.assertEqual(report["backend_root"], str(self.folder))
        self.assertEqual(report["cache_root"], str(bootstrap.ROOT / ".cache"))
        self.assertEqual(os.environ["METEOR_CACHE_ROOT"], report["cache_root"])
        self.session.close.assert_called_once_with()
        self.mocks["run"].assert_not_called()
        self.mocks["language"].assert_not_called()

    def test_launch_runs_the_app_with_the_project_and_asks_the_language_once(self):
        os.environ["METEOR_PROJECT_DATA"] = "old"
        self.assertEqual(self.start("--project", "a.mcproj"), 7)
        self.mocks["run"].assert_called_once_with(self.session, Path("a.mcproj"))
        self.mocks["language"].assert_called_once()
        self.assertNotIn("METEOR_PROJECT_DATA", os.environ)
        self.assertTrue(self.sys.dont_write_bytecode)

    def test_installed_runtime_stores_data_in_the_user_profile_and_keeps_saved_language(self):
        self.mocks["installed"].return_value = True
        with patch("meteor_align.i18n.saved_language", return_value="en"):
            self.assertEqual(self.start(), 7)
        profile = self.folder / "local" / "MeteorCraft" / "Data"
        self.assertEqual(Path(os.environ["METEOR_CACHE_ROOT"]), profile / "cache")
        self.assertEqual(Path(os.environ["METEOR_CONFIG_HOME"]), profile / "settings")
        self.assertEqual(os.environ["METEOR_LANG"], "en")
        self.mocks["language"].assert_not_called()

    def test_other_interpreter_is_relaunched_with_the_same_arguments(self):
        other = self.folder / "other.exe"
        other.write_bytes(b"")
        with patch.object(bootstrap.subprocess, "call", return_value=3) as call:
            self.assertEqual(self.start("--python", str(other), "--check"), 3)
        command = call.call_args.args[0]
        self.assertEqual(command[:3], [str(other), "-B", str(bootstrap.ROOT / "launch.py")])
        self.assertEqual(command[-1], "--check")

    def test_bad_configuration_is_reported_and_recorded(self):
        self.assert_fails("JSON 对象", config=[1])
        self.assert_fails("backend_root 必须是非空", config={"backend_root": " "})
        self.assert_fails("meteor_align/project.py", config={"backend_root": str(self.folder / "none")})
        good = {"backend_root": str(self.folder)}
        self.assert_fails("python_executable 必须是非空", config=dict(good, python_executable=5))
        self.assert_fails("找不到 Python", config=dict(good, python_executable="missing.exe"))
        self.assertEqual(self.mocks["record"].call_count, 5)

    def test_wrong_python_version_and_unopenable_backend(self):
        self.sys.version_info = (3, 12, 0)
        self.assert_fails("需要 Python 3.10")
        self.sys.version_info = (3, 10, 0)
        self.mocks["session"].side_effect = session_module.ProjectError("后端损坏")
        self.mocks["record"].reset_mock()
        self.assert_fails("后端损坏", "--check")
        self.mocks["record"].assert_not_called()  # --check only prints

    def test_runtime_marker(self):
        self.patches["installed"].stop()
        with patch.object(bootstrap, "ROOT", self.folder):
            self.assertFalse(bootstrap.installed_runtime())
            (self.folder / "runtime").mkdir()
            (self.folder / "runtime" / "python310._pth").write_bytes(b"")
            self.assertTrue(bootstrap.installed_runtime())
        self.patches["installed"].start()


if __name__ == "__main__":
    unittest.main()
