"""The base step's side panel fits its visible width, including with the longer English text."""
import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore, QtGui, QtWidgets

from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui.theme import apply_theme
from meteorcraft_ui.ui.widgets import WrappedButton, WrappedCheckBox
from meteorcraft_ui.ui.window import MainWindow


class BasePanelLayoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        apply_theme(cls.app)

    def test_nothing_is_clipped_at_a_narrow_english_width(self):
        isolation = patch.dict(os.environ, {"METEOR_LANG": "en"})
        isolation.start()
        self.addCleanup(isolation.stop)
        window = MainWindow()
        window.allow_close = True
        self.addCleanup(window.deleteLater)
        self.addCleanup(window.close)
        window.show_project("layout", "layout.mcproj", False)
        window._navigate("panorama")
        window.resize(940, 640)
        window.show()
        page = window._panorama
        area = page.context.findChild(QtWidgets.QScrollArea)
        frames = [dict(id=f"f{i}", path=f"frame_{i}.tif", usage="meteor") for i in range(3)]
        page.sequence.set_project(dict(sources=frames, meteorcraft_ui=dict(workflow="sequence")))
        thumbnail = QtGui.QImage(600, 400, QtGui.QImage.Format_RGB32)
        thumbnail.fill(0)
        page.sequence.show_frame(thumbnail)
        page.calibrate_reference.show()
        for state, mode, count, external in (("empty", "", 0, False), ("local", "local", 22, False),
                                             ("surround", "surround", 22, False), ("external", "", 0, True),
                                             ("unbroken name", "", 0, True)):
            with self.subTest(state=state):
                name = "A" * 90 + ".tif" if state == "unbroken name" else "a_very_long_external_panorama_file_name.tif"
                page._external_key = ("layout.mcproj", (name,)) if external else None
                page.preview_stack.setCurrentWidget(page.external_view if external else page.view)
                page.update(mode, "auto", count, False, None, count > 0)
                for _ in range(40):
                    self.app.processEvents()
                    QtCore.QThread.msleep(5)
                self.assertLessEqual(area.widget().width(), area.viewport().width())
                self.assertEqual(page.hold_focal.isVisible(), not external)
                for child in page.context.findChildren(QtWidgets.QWidget):
                    if child.isVisible() and isinstance(child, QtWidgets.QLabel) and child.wordWrap():
                        wrapped = child.fontMetrics().boundingRect(
                            QtCore.QRect(0, 0, child.width(), 10000), QtCore.Qt.TextWordWrap, child.text())
                        self.assertLessEqual(wrapped.width(), child.width(), child.text())
                    if not child.isVisible():
                        continue
                    right = child.mapTo(page.context, QtCore.QPoint(child.width(), 0)).x()
                    self.assertLessEqual(right, page.context.width(), child)
                    if isinstance(child, (WrappedButton, WrappedCheckBox)):
                        metrics = child.fontMetrics()
                        for line in child.wrapped_text().split("\n"):
                            self.assertLessEqual(metrics.horizontalAdvance(line), child._text_width() + 1, line)
                        self.assertGreaterEqual(child.height(),
                                                metrics.lineSpacing() * (child.wrapped_text().count("\n") + 1))


if __name__ == "__main__":
    unittest.main()
