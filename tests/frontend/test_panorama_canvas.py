"""ImageView / PreviewImageView behaviour: zoom, markers, direction drag, point picking and syncing."""
import os
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtTest import QTest

from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui.panorama import CanvasZoomBar, ImageView, PanoramaCanvas, PreviewImageView, ResetLabel


def picture(width=400, height=300):
    image = QtGui.QImage(width, height, QtGui.QImage.Format_RGB32)
    image.fill(QtCore.Qt.darkBlue)
    return image


def dispose_windows():
    # Closed windows kept alive by the test case are destroyed in arbitrary order at exit and can crash Qt.
    for widget in QtWidgets.QApplication.topLevelWidgets():
        widget.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


class CanvasTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.addCleanup(dispose_windows)  # registered first, so it runs after the views close

    def view(self, view=None, size=(200, 150)):
        view = view or ImageView()
        view.resize(*size)
        view.show()
        self.addCleanup(view.close)
        self.app.processEvents()
        return view

    def record(self, signal):
        seen = []
        signal.connect(lambda *args: seen.append(args))
        return seen

    def test_fit_pixels_and_zoom_limits(self):
        view = ImageView()
        zooms = self.record(view.zoom_changed)
        view = self.view(view)
        view.zoom(2)
        view.original_pixels()  # nothing loaded: ignored
        view.set_image(picture())
        self.assertTrue(view._fit)
        fitted = zooms[-1][0]
        self.assertLess(fitted, 100)
        view.original_pixels()
        self.assertEqual((zooms[-1], view._fit), ((100,), False))
        for _ in range(40):
            view.zoom(2)
        self.assertLessEqual(zooms[-1][0], 800)
        view.fit_image()
        self.assertEqual(zooms[-1], (fitted,))
        view.wheelEvent(QtGui.QWheelEvent(QtCore.QPointF(5, 5), QtCore.QPointF(5, 5), QtCore.QPoint(),
                                          QtCore.QPoint(0, 120), QtCore.Qt.NoButton, QtCore.Qt.NoModifier,
                                          QtCore.Qt.NoScrollPhase, False))
        self.assertGreater(zooms[-1][0], fitted)
        view.set_image(None)
        self.assertEqual(zooms[-1], (0,))

    def test_markers_guide_and_crop_overlay_are_drawn_and_cleared(self):
        view = self.view(ImageView(viewport_checker=False))
        view.set_image(picture())
        count = len(view.scene().items())
        view.set_point((.5, .5))
        view.set_point((.5, .5), (.1, .1, .2, .2))
        self.assertEqual(len(view.scene().items()), count + 1)
        view.set_mask_marker((.25, .25), 10)
        view.set_guide(True)
        self.assertEqual(len(view.scene().items()), count + 3)
        view.set_crop_overlay((0., 0., .5, 1.))
        shaded = view.grab().toImage()
        view.set_crop_overlay(None)
        self.assertNotEqual(shaded, view.grab().toImage())
        view.set_point(None)
        view.set_mask_marker(None, 1)
        view.set_guide(False)
        self.assertEqual(len(view.scene().items()), count)
        other = self.view()
        other.set_image(picture())
        other.grab()

    def test_click_selects_a_normalized_point(self):
        view = self.view(ImageView(selectable=True))
        view.set_image(picture())
        points = self.record(view.point_selected)
        center = view.mapFromScene(QtCore.QPointF(200, 150))
        QTest.mouseClick(view.viewport(), QtCore.Qt.LeftButton, pos=center)
        self.assertEqual(len(points), 1)
        self.assertAlmostEqual(points[0][0], .5, delta=.02)
        self.assertAlmostEqual(points[0][1], .5, delta=.02)
        view.set_image(picture(400, 100))  # letterboxed: a click on the margin picks nothing
        QTest.mouseClick(view.viewport(), QtCore.Qt.LeftButton, pos=QtCore.QPoint(100, 5))
        self.assertEqual(len(points), 1)

    def test_direction_drag_reports_fractions_of_the_viewport(self):
        view = self.view()
        view.set_image(picture())
        moves = self.record(view.direction_dragged)
        view.set_direction_mode(True)
        self.assertEqual(view.viewport().cursor().shape(), QtCore.Qt.CrossCursor)

        def mouse(kind, pos, buttons=QtCore.Qt.LeftButton):
            event = QtGui.QMouseEvent(kind, QtCore.QPointF(pos), QtCore.Qt.LeftButton, buttons, QtCore.Qt.NoModifier)
            {QtCore.QEvent.MouseButtonPress: view.mousePressEvent, QtCore.QEvent.MouseMove: view.mouseMoveEvent,
             QtCore.QEvent.MouseButtonRelease: view.mouseReleaseEvent}[kind](event)

        start = view.mapFromScene(QtCore.QPointF(200, 150))
        mouse(QtCore.QEvent.MouseButtonPress, start)
        mouse(QtCore.QEvent.MouseMove, start + QtCore.QPoint(20, 0))
        mouse(QtCore.QEvent.MouseButtonRelease, start + QtCore.QPoint(20, 15))
        self.assertEqual(len(moves), 2)
        self.assertGreater(moves[0][0], 0)
        self.assertEqual(moves[0][1], 0)
        self.assertGreater(moves[1][1], 0)
        view.set_direction_mode(False)
        mouse(QtCore.QEvent.MouseButtonPress, start)
        mouse(QtCore.QEvent.MouseMove, start + QtCore.QPoint(20, 0))
        mouse(QtCore.QEvent.MouseButtonRelease, start + QtCore.QPoint(20, 0))
        self.assertEqual(len(moves), 2)

    def test_space_holds_the_comparison(self):
        view = self.view()
        seen = self.record(view.compare_toggled)
        QTest.keyPress(view, QtCore.Qt.Key_Space)
        QTest.keyRelease(view, QtCore.Qt.Key_Space)
        self.assertEqual(seen, [(True,), (False,)])
        QTest.keyClick(view, QtCore.Qt.Key_A)
        view.focusOutEvent(QtGui.QFocusEvent(QtCore.QEvent.FocusOut))
        self.assertEqual(seen[-1], (False,))

    def test_one_view_follows_another(self):
        source, follower = self.view(), self.view()
        follower.sync_from(source)  # no images yet
        source.set_image(picture())
        follower.set_image(picture(200, 150))
        source.original_pixels()
        source.centerOn(100, 80)
        follower.sync_from(source)
        self.assertFalse(follower._fit)
        self.assertEqual(follower.transform().m11(), source.transform().m11())
        source.fit_image()
        follower.sync_from(source)
        self.assertTrue(follower._fit)
        follower.sync_from(source)

    def test_scrolling_a_zoomed_view_announces_the_change(self):
        view = self.view()
        view.set_image(picture())
        view.original_pixels()
        changes = self.record(view.view_changed)
        view.horizontalScrollBar().setValue(view.horizontalScrollBar().value() + 5)
        self.assertEqual(len(changes), 1)

    def test_preview_view_reports_zoom_relative_to_the_source(self):
        view = PreviewImageView()
        zooms = self.record(view.zoom_changed)
        view = self.view(view)
        view.original_pixels()
        view.zoom(2)
        view._source_size = (800, 600)
        view.set_image(picture())
        fitted = zooms[-1][0]
        view.original_pixels()
        self.assertEqual(zooms[-1], (100,))
        self.assertEqual(view.transform().m11(), 2)
        view.zoom(.5)
        self.assertEqual(zooms[-1], (50,))
        view.zoom(100)
        self.assertEqual(zooms[-1], (50,))
        view.fit_image()
        self.assertEqual(zooms[-1], (fitted,))

    def test_toolbar_and_canvas_controls(self):
        holder = QtWidgets.QWidget()
        layers = QtWidgets.QGridLayout(holder)
        view = ImageView()
        layers.addWidget(view, 0, 0)
        bar = CanvasZoomBar(view, layers)
        holder.resize(400, 300)
        holder.show()
        self.addCleanup(holder.close)
        view.set_image(picture())
        bar.pixels.click()
        self.assertEqual(bar.scale.text(), "100%")
        bar.plus.click()
        self.assertEqual(bar.scale.text(), "120%")
        bar.minus.click()
        bar.fit.click()
        self.assertTrue(view._fit)
        view.set_image(None)
        self.assertEqual(bar.scale.text(), "—")
        bar.changeEvent(QtCore.QEvent(QtCore.QEvent.PaletteChange))

        canvas = self.view(PanoramaCanvas(), (400, 300))
        canvas.set_status("标题", "标签", "说明")
        self.assertEqual((canvas.title.text(), canvas.tag.text()), ("标题", "标签"))
        canvas.image.set_image(picture())
        canvas.image.original_pixels()
        self.assertEqual(canvas.zoom_label.text(), "100%")
        for button in canvas.findChildren(QtWidgets.QPushButton):
            button.click()

    def test_double_click_resets(self):
        label = ResetLabel("x")
        label.show()
        self.addCleanup(label.close)
        seen = self.record(label.reset_requested)
        QTest.mouseDClick(label, QtCore.Qt.LeftButton)
        QTest.mouseDClick(label, QtCore.Qt.RightButton)
        self.assertEqual(len(seen), 1)


if __name__ == "__main__":
    unittest.main()
