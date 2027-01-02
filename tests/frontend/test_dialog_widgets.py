"""Cleanup confirmation, storage usage, home tiles and the materials table model."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtCore import QCoreApplication, QEvent, QPoint, Qt
from PyQt5.QtGui import QImage, QMouseEvent
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QDialog, QLabel, QPlainTextEdit, QWidget

from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui import materials
from meteorcraft_ui.ui.dialogs import NewProjectDialog, SolverSettingsDialog
from meteorcraft_ui.ui.settings import CleanupDialog, StorageCard, _byte_text
from meteorcraft_ui.ui.task_progress import TaskProgress
from meteorcraft_ui.ui.theme import apply_theme
from meteorcraft_ui.ui.widgets import HomeTile
from meteorcraft_ui.ui.window import MainWindow


class DialogWidgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QApplication.instance() or QApplication([])
        apply_theme(cls.app)

    def tearDown(self):
        for widget in self.app.topLevelWidgets():
            widget.close()
            widget.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)

    def test_byte_counts_use_the_largest_fitting_unit(self):
        self.assertIn("512", _byte_text(512))
        for size, unit in ((2048, "KiB"), (3 * 1024 ** 2, "MiB"), (5 * 1024 ** 3, "GiB")):
            with self.subTest(unit=unit):
                text = _byte_text(size)
                self.assertIn(unit, text)
                self.assertIn(f"{size:,}", text)

    def test_cleanup_lists_every_file_and_does_not_default_to_deleting(self):
        parent = QWidget()
        dialog = CleanupDialog({"path": "F:/cache", "bytes": 3, "items": [
            {"path": "F:/cache/a", "bytes": 1}, {"path": "F:/cache/b", "bytes": 2}]}, parent)
        listed = dialog.findChild(QPlainTextEdit).toPlainText().splitlines()
        self.assertEqual([line.split()[-1] for line in listed], ["F:/cache/a", "F:/cache/b"])
        self.assertFalse(dialog.confirm.isDefault())
        dialog.show()
        QTest.keyClick(dialog, Qt.Key_Return)
        self.assertNotEqual(dialog.result(), QDialog.Accepted)
        dialog.confirm.click()
        self.assertEqual(dialog.result(), QDialog.Accepted)

    def test_new_project_needs_a_name_and_a_folder(self):
        dialog = NewProjectDialog(default_directory="F:/sky")
        created = []
        dialog.create_requested.connect(lambda name, folder: created.append((name, folder)))
        dialog.name_edit.setText(" ")
        dialog._request_create()
        dialog.name_edit.setText("trip")
        dialog.directory_edit.setText("")
        dialog._request_create()
        self.assertEqual(created, [])
        with patch("meteorcraft_ui.ui.dialogs.QFileDialog.getExistingDirectory", side_effect=["", "F:/new"]):
            dialog._browse()
            self.assertEqual(dialog.directory_edit.text(), "")
            dialog._browse()
        dialog._request_create()
        self.assertEqual(created, [("trip", "F:/new")])

    def test_positioning_settings_reject_impossible_values(self):
        dialog = SolverSettingsDialog({"date": "2026-12-14", "focal_mm": 35, "sensor_width_mm": 36})
        results = []
        dialog.accepted.connect(lambda: results.append(True))
        for field, value in (("date", "14/12/2026"), ("date", "1800-01-01"), ("focal_mm", "5000"),
                             ("sensor_width_mm", "wide")):
            previous = dialog.fields[field].text()
            dialog.fields[field].setText(value)
            dialog._confirm()
            dialog.fields[field].setText(previous)
        self.assertEqual(results, [])
        dialog._confirm()
        self.assertEqual(results, [True])

    def test_home_screen_shows_the_app_version(self):
        from meteorcraft_ui import __version__
        window = MainWindow()
        self.addCleanup(setattr, window, "allow_close", True)
        self.assertIn(__version__, window._home_version.text())

    def test_progress_card_can_be_dragged_and_finishes_with_a_tick(self):
        window = MainWindow()
        window.resize(1000, 700)
        window.show()
        self.addCleanup(setattr, window, "allow_close", True)
        progress = TaskProgress(window, stop=lambda: None)
        progress.progress_active = True
        progress._place_progress()
        card = progress.progress_card
        start = card.pos()

        def mouse(kind, position, button=Qt.LeftButton):
            progress.eventFilter(card, QMouseEvent(kind, QPoint(5, 5), position, button, button, Qt.NoModifier))

        origin = card.mapToGlobal(QPoint(5, 5))
        mouse(QEvent.MouseButtonPress, origin)
        mouse(QEvent.MouseMove, origin + QPoint(-30, -40))
        mouse(QEvent.MouseButtonRelease, origin + QPoint(-30, -40))
        self.assertIsNone(progress.drag_origin)
        self.assertNotEqual(card.pos(), start)
        bar = progress.total_progress
        with patch("meteorcraft_ui.ui.task_progress.reduced_motion", return_value=False):
            bar.complete()
            for at in (0., .5, 1.):
                bar._finish.setCurrentTime(round(at * bar._finish.duration()))
                self.assertFalse(card.grab().isNull())
        bar.resume_progress()
        progress.progress_active = False
        window.allow_close = True

    def test_storage_usage_shows_only_the_figures_reported(self):
        card = StorageCard("缓存", "cache", None)
        card.set_usage({"bytes": 10})
        short = card.usage.text()
        card.set_usage({"bytes": 10, "project_cache_bytes": 20, "filesystem_free_bytes": 30})
        self.assertTrue(card.usage.text().startswith(short))
        self.assertIn("20", card.usage.text())
        self.assertIn("30", card.usage.text())

    def test_home_tile_reacts_to_hover_and_enter(self):
        tile = HomeTile("new", "title", "description")
        tile.show()
        self.app.processEvents()
        clicks = []
        tile.clicked.connect(lambda: clicks.append(True))
        for key in (Qt.Key_Return, Qt.Key_Enter, Qt.Key_Space):
            QTest.keyClick(tile, key)
        self.assertEqual(len(clicks), 3)
        with patch("meteorcraft_ui.ui.motion.reduced_motion", return_value=False), \
                patch.object(tile, "underMouse", return_value=True):
            tile._refresh()
            self.assertTrue(tile._card.property("active"))
            self.assertIsNotNone(tile._card._previous)
            self.assertFalse(tile.grab().isNull())
            tile._card.set_warmth(1.0)
        self.assertIsNone(tile._card._previous)

    def test_dropped_paths_that_cannot_be_read_are_ignored(self):
        with TemporaryDirectory() as folder:
            folder = Path(folder)
            (folder / "b.TIF").write_bytes(b"")
            (folder / "a.tiff").write_bytes(b"")
            (folder / "note.txt").write_bytes(b"")
            self.assertEqual([Path(path).name for path in materials._collect_dropped_tiffs([folder])],
                             ["a.tiff", "b.TIF"])
            self.assertFalse(materials._can_preview_drop(folder / "missing.tif"))
            with patch.object(Path, "iterdir", side_effect=OSError):
                self.assertEqual(materials._collect_dropped_tiffs([folder]), [])

    def test_thumbnail_caches_stay_bounded_and_explain_failures(self):
        rows = [materials.Material.from_source({"id": name, "path": name + ".tif", "usage": "base",
                                                "content_role": "sky"}) for name in "abc"]
        model = materials.MaterialsModel()
        model.rows = rows
        model.thumbnail_capacity = 1
        image = QImage(8, 8, QImage.Format_RGB32)
        image.fill(0)
        first, second = model.index(0, model.THUMBNAIL), model.index(1, model.THUMBNAIL)
        untouched = model.data(first, Qt.ToolTipRole)
        model.set_thumbnail(rows[0], image)
        model.set_thumbnail(rows[1], image)
        self.assertFalse(model.thumbnail_known(rows[0]))
        self.assertTrue(model.thumbnail_known(rows[1]))
        self.assertEqual(model.data(first, Qt.ToolTipRole), untouched)
        model.set_thumbnail(rows[1], None, "broken")
        self.assertEqual(model.data(second, Qt.ToolTipRole), "broken")
        model.set_thumbnail(rows[2], None, "gone")
        self.assertFalse(model.thumbnail_known(rows[1]))
        self.assertIsNone(model.data(model.index(-1, 0)))


if __name__ == "__main__":
    unittest.main()
