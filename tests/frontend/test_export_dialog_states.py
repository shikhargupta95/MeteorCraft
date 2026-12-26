"""Panorama export dialog capacity checks and the manual-pair dialog's undo and cancel."""

import os
import shutil
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt5.QtCore import QCoreApplication, QEvent
from PyQt5.QtWidgets import QApplication, QLabel

from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui.ha_view import ManualPairsDialog
from meteorcraft_ui.ui.stitch_export_dialog import StitchExportDialog
from meteorcraft_ui.ui.theme import apply_theme
from tests.tempcache import cache_root


class ExportDialogStateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QApplication.instance() or QApplication([])
        apply_theme(cls.app)

    def setUp(self):
        fixture = TemporaryDirectory(dir=cache_root())
        self.addCleanup(fixture.cleanup)
        self.folder = Path(fixture.name).resolve()
        self.addCleanup(self.dispose_windows)

    def dispose_windows(self):
        for widget in self.app.topLevelWidgets():
            widget.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)

    def test_source_profile_is_named_and_the_work_folder_can_be_chosen(self):
        dialog = StitchExportDialog((200, 100), default_directory=self.folder,
                                    source_profile_name="Adobe RGB (1998)")
        self.assertIn("Adobe RGB 1998", dialog.color.itemText(0))
        first, second = self.folder / "one", self.folder / "two"
        browse = dialog.work_drive.findData("browse")
        target = "meteorcraft_ui.ui.stitch_export_dialog.QFileDialog.getExistingDirectory"
        with patch(target, side_effect=["", str(first), str(second)]):
            dialog._select_workspace(browse)
            self.assertIsNone(dialog.work_parent)
            dialog._select_workspace(browse)
            dialog._select_workspace(dialog.work_drive.findData("browse"))
        self.assertEqual(dialog.work_parent, second)
        self.assertEqual(dialog.work_drive.count(), 3)
        dialog._select_workspace(0)
        self.assertIsNone(dialog.work_parent)

    def test_meteor_pair_export_is_blocked_without_disk_space(self):
        usage = shutil.disk_usage(self.folder)
        with patch("meteor_align.formal_meteor_export.requirements", return_value=(10 ** 9, 10 ** 9)):
            for free, allowed in ((10 ** 12, True), (1, False)):
                with self.subTest(free=free), patch("shutil.disk_usage", return_value=usage._replace(free=free)):
                    dialog = StitchExportDialog((200, 100), default_directory=self.folder, pair_plan={"a": 1})
                    self.assertEqual(dialog.next_button.isEnabled(), allowed)
                    self.assertFalse(dialog.depth.isEnabled())
                    self.assertTrue(any(str(self.folder) in text.text() for text in dialog.findChildren(QLabel)))
        with patch("meteor_align.formal_meteor_export.requirements", side_effect=ValueError("无法估算")):
            dialog = StitchExportDialog((200, 100), default_directory=self.folder, pair_plan={"a": 1})
        self.assertEqual(dialog.capacity_hint.text(), "无法估算")
        self.assertFalse(dialog.next_button.isEnabled())

    def test_manual_pairs_undo_and_cancel_wait_for_the_pixel_read(self):
        image = np.zeros((30, 40, 3), np.uint8)
        release = threading.Event()
        self.addCleanup(release.set)

        def read_region(kind, point, cancelled):
            release.wait(10)
            raise ValueError("读取失败")

        dialog = ManualPairsDialog(None, image, (40, 30), image, (40, 30), [{"source": [1, 1], "target": [2, 2]}],
                                   read_region)
        dialog.show()
        dialog._undo()
        self.assertEqual(dialog.pairs, [])
        dialog._pending = [3, 3]
        dialog._undo()
        self.assertIsNone(dialog._pending)
        dialog._open_region("ha", [3, 3])
        dialog._open_region("base", [3, 3])
        dialog.close()
        self.assertTrue(dialog.isVisible())
        release.set()
        deadline = time.monotonic() + 20
        while dialog.isVisible():
            self.assertLess(time.monotonic(), deadline)
            self.app.processEvents()
            time.sleep(.005)
        self.assertEqual(dialog.result(), dialog.Rejected)


if __name__ == "__main__":
    unittest.main()
