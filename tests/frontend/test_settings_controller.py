"""SettingsController results, failures, log export, notices and the first-run language chooser."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtCore import QCoreApplication, QEvent, QObject, QTimer
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import QApplication, QDialog, QFileDialog, QMessageBox, QPushButton, QTextBrowser

from meteor_align import raw_workspace
from meteorcraft_ui import settings as settings_module
from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.settings import SettingsController
from meteorcraft_ui.ui import language
from meteorcraft_ui.ui.theme import apply_theme
from meteorcraft_ui.ui.window import MainWindow
from tests.tempcache import cache_root


RECORD = {"performance_mode": "auto", "max_workers": 4, "effective_workers": 2, "cores": 8,
          "star_choices": [1, 2], "cache_mb": 100, "logs_mb": 100, "cache_dir": "C:/cache", "logs_dir": "C:/logs"}
NOTICES = "# 声明\n\n| 组件 | 许可 |\n| --- | --- |\n| Qt | GPL |\n| numpy | BSD |\n\n---\n\n感谢。\n"


class Owner(QObject):
    def __init__(self, window):
        super().__init__()
        self.window = window
        self.busy = False
        self.meteors, self.exports = Mock(), Mock()


class SettingsControllerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QApplication.instance() or QApplication([])
        apply_theme(cls.app)

    def setUp(self):
        folder = TemporaryDirectory(dir=cache_root())
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        environment = patch.dict(os.environ, {"METEOR_CONFIG_HOME": str(self.folder)})
        environment.start()
        self.addCleanup(environment.stop)
        self.window = MainWindow()
        self.window.show_project("设置", "a.mcproj", False)
        self.window.show()
        self.addCleanup(self.close_window)
        self.owner = Owner(self.window)
        self.backend = Mock()
        self.controller = SettingsController(self.owner, self.backend)
        self.page = self.window._settings
        self.error = patch.object(self.window, "show_error").start()
        self.message = patch.object(self.page, "set_message").start()
        self.addCleanup(patch.stopall)

    def close_window(self):
        self.window.allow_close = True
        self.window.close()
        self.window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)

    def settle(self):
        for _ in range(500):
            self.app.processEvents()
            if self.controller._worker is None:
                return
            self.controller._worker.wait(10)
        self.fail("settings worker did not finish")

    def messages(self):
        return [call.args[0] for call in self.message.call_args_list]

    def test_load_save_and_busy_backend(self):
        self.backend.load.return_value = RECORD
        self.backend.save.return_value = dict(RECORD, busy=True)
        self.controller.refresh()
        self.assertTrue(self.owner.busy)
        self.settle()
        self.assertFalse(self.owner.busy)
        self.assertEqual(self.controller._record, RECORD)
        self.controller.save({"logs_mb": 120})
        self.settle()
        self.backend.save.assert_called_once_with({"logs_mb": 120})
        self.assertEqual(self.messages()[-1], "有其他处理任务运行，暂不能更改设置。")
        self.backend.save.return_value = RECORD
        self.controller.save({"logs_mb": 130})
        self.settle()
        self.assertEqual(self.messages()[-1], "设置已保存。")

    def test_raw_folder_usage_is_counted_on_the_worker(self):
        with TemporaryDirectory() as folder, patch.object(self.page.raw_folder, "set_usage") as show, \
                patch.object(raw_workspace, "working_folder", return_value=Path(folder)):
            Path(folder, "photo.tif").write_bytes(b"123")
            self.page.raw_usage_requested.emit()
            self.assertTrue(self.owner.busy)
            self.settle()
        show.assert_called_once_with(3)
        self.assertFalse(self.owner.busy)
        with patch.object(raw_workspace, "working_folder", return_value=None), \
                patch.object(self.page.raw_folder, "refresh") as refresh:
            self.page.raw_usage_requested.emit()
        refresh.assert_called_once_with()
        self.assertIsNone(self.controller._worker)

    def test_refresh_waits_for_the_project_task(self):
        self.owner.busy = True
        self.controller.refresh()
        self.backend.load.assert_not_called()
        self.assertIn("任务结束后读取设置", self.messages()[-1])
        self.owner.busy = False
        with patch.object(self.controller, "refresh") as refresh:
            type(self.window).settings_visible  # property exists on the real window
            with patch.object(type(self.window), "settings_visible", True):
                self.controller._refresh_if_visible()
            refresh.assert_called_once_with()
            with patch.object(type(self.window), "settings_visible", False):
                self.controller._refresh_if_visible()
            self.assertFalse(self.controller._read_after_busy)
        self.controller._read_after_busy = True
        with patch.object(QTimer, "singleShot") as later:
            self.controller._project_busy_changed(False)
        later.assert_called_once()
        self.assertFalse(self.controller._start("load") and self.controller._start("load"))  # one job at a time
        self.backend.load.return_value = RECORD
        self.settle()

    def test_usage_and_backend_error(self):
        usage = {"bytes": 10, "files": 1, "busy": False}
        self.backend.usage.return_value = usage
        with patch.object(self.page, "set_usage") as show:
            self.controller.usage("cache")
            self.settle()
            self.controller.usage("other")
        show.assert_called_once_with("cache", usage)
        self.backend.usage.side_effect = OSError("读取失败")
        self.controller.usage("logs")
        self.settle()
        self.error.assert_called_once_with("读取失败")
        self.assertFalse(self.owner.busy)

    def cleanup(self, plan, answer=QDialog.Accepted):
        self.backend.plan_cleanup.return_value = plan
        with patch.object(settings_module.CleanupDialog, "exec_", return_value=answer):
            self.controller.cleanup("cache")
            self.settle()
            self.settle()

    def test_cleanup_only_applies_a_confirmed_plan(self):
        plan = {"kind": "cache", "items": [{"path": "a", "bytes": 5}], "bytes": 5, "count": 1}
        self.backend.apply_cleanup.return_value = {"kind": "cache", "removed_count": 1, "removed_bytes": 5,
                                                   "usage": {"bytes": 0, "files": 0}}
        dialog = Mock()
        dialog.return_value.exec_.return_value = QDialog.Rejected
        with patch.object(settings_module, "CleanupDialog", dialog):
            self.backend.plan_cleanup.return_value = plan
            self.controller.cleanup("cache")
            self.settle()
        self.assertEqual(self.messages()[-1], "已取消清理。")
        self.backend.apply_cleanup.assert_not_called()
        dialog.return_value.exec_.return_value = QDialog.Accepted
        with patch.object(settings_module, "CleanupDialog", dialog), patch.object(self.page, "set_usage") as show:
            self.controller.cleanup("cache")
            self.settle()
            self.settle()
        self.backend.apply_cleanup.assert_called_once_with(plan)
        show.assert_called_once_with("cache", {"bytes": 0, "files": 0})
        self.assertIn("已清理 1 个文件", self.messages()[-1])
        self.cleanup({"busy": True})
        self.assertIn("当前无法清理", self.messages()[-1])
        self.cleanup({"items": []})
        self.assertIn("没有符合条件", self.messages()[-1])
        self.assertFalse(self.owner.busy)

    def test_theme_and_language_failures_restore_the_shown_choice(self):
        self.app.setProperty("meteorcraftTheme", "dark")
        self.page.theme_choices["light"].setChecked(True)
        with patch.object(settings_module, "change_theme", side_effect=OSError("无法保存主题设置。")):
            self.controller._change_theme("light")
        self.assertTrue(self.page.theme_choices["dark"].isChecked())
        self.assertEqual(self.messages()[-1], "无法保存主题设置。")
        self.controller._change_language("en")
        self.assertEqual(self.messages()[-1], "重启 MeteorCraft 后生效。")
        self.page.language_choices["en"].setChecked(True)
        with patch.object(settings_module, "save_language", side_effect=OSError):
            self.controller._change_language("en")
        self.assertEqual(self.messages()[-1], "无法保存语言设置。")
        self.assertTrue(self.page.language_choices[settings_module.language()].isChecked())

    def test_open_directory_reports_failure(self):
        self.controller._record = RECORD
        with patch.object(QDesktopServices, "openUrl", return_value=False) as opened:
            self.controller.open_directory("cache")
            self.controller.open_directory("elsewhere")
        self.assertEqual(opened.call_count, 1)
        self.error.assert_called_once_with("无法打开当前存储目录。")

    def export_to(self, chosen):
        with patch.object(QFileDialog, "getSaveFileName", return_value=(chosen, "")):
            self.controller.export_logs()

    def test_export_logs_writes_the_log_with_a_suffix(self):
        self.backend.diagnostic_log.return_value = "日志内容\n"
        self.export_to("")
        self.backend.diagnostic_log.assert_not_called()
        self.export_to(str(self.folder / "out"))
        self.assertEqual((self.folder / "out.log").read_text("utf-8"), "日志内容\n")
        self.assertEqual(self.messages()[-1], "日志已导出：out.log")
        self.export_to(str(self.folder / "missing" / "out.log"))
        self.assertIn("无法导出日志", self.error.call_args.args[0])

    def test_notices_dialog_shows_the_file_as_a_styled_table(self):
        (self.folder / "THIRD_PARTY_NOTICES.md").write_bytes(NOTICES.encode())
        self.owner.session = SimpleNamespace(_backend=SimpleNamespace(_root=self.folder))
        seen = {}

        def shown(dialog):
            browser = dialog.findChild(QTextBrowser)
            seen["text"] = browser.toPlainText()
            seen["running"] = self.controller.running
            for button in dialog.findChildren(QPushButton):
                button.click()
                break
            return dialog.result()

        with patch.object(QDialog, "exec_", shown):
            self.controller.show_notices()
            self.settle()
        for part in ("Qt", "BSD", "感谢。"):
            self.assertIn(part, seen["text"])
        self.assertNotIn("---", seen["text"])
        self.assertTrue(seen["running"])
        self.assertFalse(self.controller.running)

    def test_backend_is_created_from_the_project_backend_root(self):
        controller = SettingsController(self.owner)
        self.owner.session = SimpleNamespace(_backend=SimpleNamespace(_root=self.folder))
        with patch("meteorcraft_ui.backend.settings.SettingsBackend") as backend:
            self.assertIs(controller._service(), backend.return_value)
            controller._service()
        backend.assert_called_once_with(self.folder)

    def test_language_chooser_saves_the_clicked_choice(self):
        code = next(iter(language.LANGUAGES))

        def click_first(box):
            self.clicked = next(b for b in box.buttons() if b.text() == language.LANGUAGES[code])

        with patch.object(QMessageBox, "exec_", click_first), \
                patch.object(QMessageBox, "clickedButton", lambda box: self.clicked):
            self.assertEqual(language.choose_language(self.folder), code)
            with patch.object(language, "save_language", side_effect=OSError):
                self.assertEqual(language.choose_language(self.folder), code)
            os.environ.pop("METEOR_LANG", None)
            with patch.object(language, "create_application"):
                language.first_run_language(self.folder)
            self.assertEqual(os.environ["METEOR_LANG"], code)
        with patch.object(QMessageBox, "exec_", lambda box: None):
            self.assertIsNone(language.choose_language(self.folder))


if __name__ == "__main__":
    unittest.main()
