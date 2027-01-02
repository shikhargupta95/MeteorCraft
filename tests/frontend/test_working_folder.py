"""First-start folder question, the space confirmation, and the settings card."""

import os
import shutil
import unittest
from collections import namedtuple
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore
from PyQt5.QtGui import QWheelEvent
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QDialog, QFileDialog, QLabel

from meteor_align import raw_workspace
from meteorcraft_ui import app as app_module
from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui import working_folder as ui
from meteorcraft_ui.ui.settings import SettingsPage
from meteorcraft_ui.ui.theme import apply_theme

Usage = namedtuple("Usage", "total used free")
PLENTY, LITTLE = Usage(0, 0, 500 * 10**9), Usage(0, 0, 10**9)


def texts(widget):
    return "\n".join(item.text() for item in widget.findChildren(QLabel) if not item.isHidden())


class WorkingFolderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QApplication.instance() or QApplication([])
        apply_theme(cls.app)

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        environment = patch.dict(os.environ, METEOR_CONFIG_HOME=str(self.root / "settings"),
                                 METEOR_CACHE_ROOT=str(self.root / "cache"))
        environment.start()
        self.addCleanup(environment.stop)
        self.folder = self.root / "photos"
        self.disk = patch.object(shutil, "disk_usage", return_value=PLENTY).start()
        self.addCleanup(patch.stopall)
        patch.object(ui, "default_folder", return_value=self.folder).start()

    def answer(self, accept):
        """Stand in for the user at the next folder dialogs; returns the dialogs seen."""
        seen = []

        def run(dialog):
            seen.append(dialog)
            (dialog.accept if accept else dialog.reject)()
            return dialog.result()

        patch.object(ui.WorkingFolderDialog, "exec_", run).start()
        return seen

    def test_first_start_asks_once_and_later_is_remembered(self):
        seen = self.answer(False)
        ui.offer_working_folder(None)
        ui.offer_working_folder(None)
        self.assertEqual(len(seen), 1)
        self.assertFalse(self.folder.exists())
        self.assertIsNone(ui.ensure_working_folder(None))  # the first raw import asks again
        self.assertEqual(len(seen), 2)

    def test_accepting_creates_and_remembers_the_folder(self):
        seen = self.answer(True)
        ui.offer_working_folder(None)
        self.assertEqual(raw_workspace.working_folder(), self.folder)
        self.assertEqual(ui.ensure_working_folder(None), self.folder)
        ui.offer_working_folder(None)
        self.assertEqual(len(seen), 1)

    def test_free_space_follows_the_typed_path_and_warns_when_low(self):
        dialog = ui.WorkingFolderDialog()
        self.assertIn("500.0 GB", dialog.free.text())
        self.assertIn("3,319", dialog.free.text())
        self.assertTrue(dialog.warning.isHidden())
        self.disk.return_value = LITTLE
        dialog.field.setText(str(self.root / "other"))
        self.assertFalse(dialog.warning.isHidden())
        dialog.field.setText("relative")
        self.assertIn("无法读取", dialog.free.text())

    def test_a_refused_folder_keeps_the_dialog_open(self):
        dialog = ui.WorkingFolderDialog()
        blocker = self.root / "file"
        blocker.write_bytes(b"x")
        for path in ("relative", self.root / "cache" / "raw", blocker / "below"):
            dialog.field.setText(str(path))
            dialog.accept()
            self.assertNotEqual(dialog.result(), QDialog.Accepted)
            self.assertFalse(dialog.error.isHidden(), path)
        self.assertFalse(Path("relative").exists())
        self.assertIsNone(raw_workspace.saved_folder())

    def test_an_unavailable_folder_is_named_and_browse_fills_the_field(self):
        self.folder.mkdir()
        raw_workspace.set_working_folder(self.folder)
        self.folder.rmdir()
        dialog = ui.WorkingFolderDialog(later=False)
        self.assertIn("当前不可用", texts(dialog))
        self.assertEqual(dialog.field.text(), str(self.folder))
        with patch.object(QFileDialog, "getExistingDirectory", return_value=str(self.root)):
            dialog._browse()
        self.assertEqual(dialog.field.text(), str(self.root))

    def test_enough_space_starts_on_enter(self):
        dialog = ui.ConfirmSpaceDialog(800, 100 * 10**9, self.folder)
        dialog.show()
        for part in ("800", "100.0 GB", "2.1 GB", "500.0 GB"):
            self.assertIn(part, dialog.summary.text())
        self.assertEqual(dialog.field.text(), str(self.folder))
        self.assertTrue(dialog.warning.isHidden())
        self.assertTrue(dialog.change.isHidden())
        QTest.keyClick(dialog, QtCore.Qt.Key_Return)
        self.assertEqual(dialog.result(), QDialog.Accepted)

    def test_low_space_never_continues_on_enter_and_offers_another_folder(self):
        self.disk.return_value = LITTLE
        seen = self.answer(False)
        dialog = ui.ConfirmSpaceDialog(800, 100 * 10**9, self.folder)
        dialog.show()
        self.assertFalse(dialog.warning.isHidden())
        self.assertFalse(dialog.proceed.isDefault() or dialog.proceed.autoDefault())
        self.assertTrue(dialog.change.isDefault())
        QTest.keyClick(dialog, QtCore.Qt.Key_Return)
        self.assertEqual(len(seen), 1)
        self.assertNotEqual(dialog.result(), QDialog.Accepted)
        self.assertIsNone(raw_workspace.saved_folder())
        QTest.keyClick(dialog, QtCore.Qt.Key_Escape)
        self.assertEqual(dialog.result(), QDialog.Rejected)

    def test_changing_to_a_roomier_folder_updates_the_confirmation(self):
        self.disk.return_value = LITTLE
        dialog = ui.ConfirmSpaceDialog(8, 10**9, self.root / "old")
        self.answer(True)
        self.disk.return_value = PLENTY
        dialog.change.click()
        self.assertEqual(dialog.field.text(), str(self.folder))
        self.assertEqual(dialog.proceed.text(), "开始转换")

    def test_confirm_space_returns_the_answer(self):
        for code, expected in ((QDialog.Accepted, True), (QDialog.Rejected, False)):
            with patch.object(ui.ConfirmSpaceDialog, "exec_", return_value=code):
                self.assertIs(ui.confirm_space(None, 1, 1, self.folder), expected)

    def test_default_folder_is_on_the_roomiest_fixed_drive(self):
        patch.stopall()
        usage = {"C:\\": 5, "D:\\": 9, "E:\\": OSError()}

        def disk_usage(root):
            if isinstance(usage[root], OSError):
                raise usage[root]
            return Usage(0, 0, usage[root])

        with patch.object(ui, "_fixed_drives", return_value=list(usage)), \
                patch.object(shutil, "disk_usage", disk_usage), \
                patch.object(Path, "home", return_value=Path("C:/Users/me")):
            self.assertEqual(ui.default_folder(), Path("D:/MeteorCraft/TIFF"))
            usage["D:\\"] = 1
            self.assertEqual(ui.default_folder(), Path("C:/Users/me/MeteorCraft/TIFF"))

    def test_settings_card_shows_and_changes_the_folder(self):
        page = SettingsPage()
        card = page.raw_folder
        card.refresh()
        self.assertEqual(card.directory.text(), "")
        self.assertFalse(card.open.isEnabled() or card.calculate.isEnabled())
        self.folder.mkdir()
        with patch.object(QFileDialog, "getExistingDirectory", return_value=str(self.folder)):
            card.change.click()
        self.assertEqual(raw_workspace.working_folder(), self.folder)
        self.assertEqual(card.directory.text(), str(self.folder))
        self.assertEqual(card.free.text(), "500.0 GB")
        card.set_usage(2 * 10**9)
        self.assertIn("2.0 GB", card.usage.text())
        with patch.object(QFileDialog, "getExistingDirectory", return_value=str(self.root / "cache")):
            (self.root / "cache").mkdir(exist_ok=True)
            card.change.click()
        self.assertIn("缓存", card.state.text())
        self.assertEqual(raw_workspace.working_folder(), self.folder)
        with patch("PyQt5.QtGui.QDesktopServices.openUrl", return_value=True) as opened:
            card.open.click()
        opened.assert_called_once()
        self.folder.rmdir()
        card.refresh()
        self.assertEqual(card.directory.text(), str(self.folder))
        self.assertFalse(card.state.isHidden())
        self.assertFalse(card.open.isEnabled())
        page.deleteLater()

    def test_settings_card_chooses_the_converter(self):
        patch.dict(os.environ, ProgramFiles=str(self.root)).start()
        page = SettingsPage()
        card = page.raw_folder
        with patch("PyQt5.QtGui.QDesktopServices.openUrl") as opened:
            card.refresh()
            opened.assert_not_called()
            card.download.click()
        self.assertTrue(opened.call_args.args[0].toString().startswith("https://helpx.adobe.com/"))
        self.assertTrue(card.decoder.currentData())  # suggested by default
        self.assertEqual((card.converter.text(), card.converter.placeholderText()), ("", "未安装"))
        exe = self.root / "Adobe DNG Converter.exe"
        exe.write_bytes(b"MZ")
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(self.root / "other.exe"), "")):
            card.browse.click()
        self.assertIn("Adobe DNG Converter.exe", card.state.text())
        with patch.object(QFileDialog, "getOpenFileName", return_value=(str(exe), "")):
            card.browse.click()
        self.assertEqual(card.converter.text(), str(exe))
        card.decoder.setCurrentIndex(1)
        card.decoder.activated.emit(1)
        self.assertIsNone(raw_workspace.adobe_converter())
        self.assertEqual((card.converter.text(), card.converter.placeholderText()), ("", "未使用"))
        page.deleteLater()

    def test_settings_card_chooses_the_meteor_frame_format(self):
        page = SettingsPage()
        card = page.raw_folder
        card.refresh()
        self.assertEqual(card.encoding.currentData(), "tiff16")
        card.encoding.setCurrentIndex(1)
        card.encoding.activated.emit(1)
        self.assertEqual(raw_workspace.meteor_encoding(), "jpeg")
        card.refresh()
        self.assertEqual(card.encoding.currentData(), "jpeg")
        with patch.object(raw_workspace, "_write", side_effect=OSError("full")):
            card.encoding.setCurrentIndex(0)
            card.encoding.activated.emit(0)
        self.assertIn("full", card.state.text())
        page.deleteLater()

    def test_scrolling_over_the_converter_choice_changes_nothing(self):
        page = SettingsPage()
        card = page.raw_folder
        card.refresh()
        wheel = QWheelEvent(QtCore.QPointF(5, 5), QtCore.QPointF(5, 5), QtCore.QPoint(), QtCore.QPoint(0, -120),
                            QtCore.Qt.NoButton, QtCore.Qt.NoModifier, QtCore.Qt.NoScrollPhase, False)
        QApplication.sendEvent(card.decoder, wheel)
        self.assertEqual(card.decoder.currentIndex(), 0)
        self.assertTrue(raw_workspace.adobe_enabled())
        page.deleteLater()

    def test_usage_cannot_be_asked_for_while_a_task_runs(self):
        self.folder.mkdir()
        raw_workspace.set_working_folder(self.folder)
        page = SettingsPage()
        card = page.raw_folder
        card.refresh()
        self.assertTrue(card.calculate.isEnabled())
        page.set_project_busy(True)
        self.assertFalse(card.calculate.isEnabled())
        card.refresh()
        self.assertFalse(card.calculate.isEnabled())
        page.set_project_busy(False)
        self.assertTrue(card.calculate.isEnabled())
        page.deleteLater()

    def test_first_start_mentions_the_converter_only_when_it_is_missing(self):
        patch.dict(os.environ, ProgramFiles=str(self.root)).start()
        self.assertIn("Adobe", texts(ui.WorkingFolderDialog()))
        raw_workspace.set_adobe_converter(False)
        self.assertNotIn("Adobe", texts(ui.WorkingFolderDialog()))

    def test_only_a_plain_start_offers_the_folder(self):
        for crashed, project, offered in ((False, None, 1), (True, None, 0), (False, Path("a.mcproj"), 0)):
            application = Mock()
            application.exec_.return_value = 0
            with patch.object(app_module, "create_application", return_value=application), \
                    patch.object(app_module, "apply_theme"), patch.object(app_module, "saved_theme"), \
                    patch.object(app_module, "MainWindow"), patch.object(app_module, "ProjectController"), \
                    patch.object(app_module, "offer_working_folder") as offer, \
                    patch("meteorcraft_ui.reopen.Reopen", return_value=Mock(crashed=crashed)), \
                    patch("meteor_align.formal_workspace.recover_workspaces"), \
                    patch.object(QtCore.QTimer, "singleShot", lambda _, call: call()):
                app_module.run(Mock(), project)
            self.assertEqual(offer.call_count, offered, (crashed, project))


if __name__ == "__main__":
    unittest.main()
