"""Custom caption: native message handling against a fake user32, button state and placement."""
import ctypes
from ctypes import wintypes as wt
import os
import unittest
from unittest.mock import MagicMock, Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore, QtGui, QtWidgets

from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui import frameless
from meteorcraft_ui.ui.frameless import NativeFrame, WindowControls


class Settings(dict):
    setValue = dict.__setitem__

    def value(self, key, default=None, type=None):
        return self.get(key, default)


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def make_window(self):
        window = QtWidgets.QWidget()
        window.resize(600, 400)
        bar = QtWidgets.QWidget(window)
        bar.setGeometry(0, 0, 600, 40)
        row = QtWidgets.QHBoxLayout(bar)
        row.setContentsMargins(0, 0, 0, 0)
        title = QtWidgets.QLabel("t", bar)
        title.setFixedWidth(80)
        row.addWidget(title)
        action = QtWidgets.QPushButton("x", bar)
        row.addWidget(action)
        row.addStretch()
        controls = WindowControls(window)
        row.addWidget(controls)
        window.show()
        self.addCleanup(window.close)
        self.app.processEvents()
        return window, bar, controls, title, action


class ControlTests(Base):
    def test_buttons_drive_the_window_and_follow_its_state(self):
        window, bar, controls, *_ = self.make_window()
        buttons = {b.action: b for b in controls.findChildren(frameless.CaptionButton)}
        self.assertEqual(buttons["max"].toolTip(), "最大化")
        buttons["max"].click()
        self.app.processEvents()
        self.assertTrue(window.isMaximized())
        self.assertEqual(buttons["max"].toolTip(), "还原")
        buttons["max"].click()
        self.app.processEvents()
        self.assertFalse(window.isMaximized())
        buttons["min"].click()
        self.assertTrue(window.windowState() & QtCore.Qt.WindowMinimized)
        buttons["close"].click()
        self.assertFalse(window.isVisible())

    def test_hover_focus_and_painting_in_each_state(self):
        window, bar, controls, *_ = self.make_window()
        for button in controls.findChildren(frameless.CaptionButton):
            for family in (button.family, None):
                button.family = family
                self.app.sendEvent(button, QtCore.QEvent(QtCore.QEvent.Enter))
                self.assertTrue(button.pointer_hover)
                button.hover_fade.snap(1)
                button.setDown(True)
                button.grab()
                button.setDown(False)
                button.setFocus(QtCore.Qt.TabFocusReason)
                button.grab()
                self.app.sendEvent(button, QtCore.QEvent(QtCore.QEvent.Leave))
                self.assertFalse(button.pointer_hover)
            button.set_native_hover(True)
            self.assertTrue(button.native_hover)
            button.changeEvent(QtCore.QEvent(QtCore.QEvent.PaletteChange))
            button.hide()
            self.assertFalse(button.native_hover)
            self.assertEqual(button.hover_fade.value, 0)
        window.showMaximized()
        buttons = controls.findChildren(frameless.CaptionButton)
        buttons[1].family = None
        buttons[1].show()
        buttons[1].grab()


class NativeFrameTests(Base):
    def setUp(self):
        self.window, self.bar, self.controls, self.title, self.action = self.make_window()
        self.frame = NativeFrame(self.window)
        self.frame.hwnd = wt.HWND(77)
        self.frame.bars = [(self.bar, self.controls, self.title)]
        self.user = self.frame.user = MagicMock()
        self.user.IsZoomed.return_value = 0

    def send(self, code, lparam=0, hwnd=77, kind=b"windows_generic_MSG"):
        msg = wt.MSG()
        msg.hWnd, msg.message, msg.lParam = hwnd, code, lparam
        return self.frame.event(kind, ctypes.addressof(msg))

    def at(self, point):
        return (point.y() << 16) | (point.x() & 0xffff)

    def center(self, widget):
        return widget.mapTo(self.window, widget.rect().center())

    def test_hit_test_edges_caption_and_controls(self):
        hit = lambda x, y: self.frame.hit(QtCore.QPoint(x, y))[0]
        self.assertEqual((hit(1, 1), hit(300, 1), hit(599, 399), hit(1, 200)), (13, 12, 17, 10))
        self.assertEqual(hit(300, 200), 1)
        code, button = self.frame.hit(self.center(self.controls.max_button))
        self.assertEqual((code, button), (9, self.controls.max_button))
        self.assertEqual(self.frame.hit(self.center(self.title))[0], 2)
        self.assertEqual(self.frame.hit(self.center(self.action))[0], 1)

    def test_messages_for_other_windows_are_ignored(self):
        self.assertIsNone(self.send(0x84, hwnd=5))
        self.assertIsNone(self.send(0x84, kind=b"xcb"))
        self.assertIsNone(self.send(0x999))
        self.frame.hwnd = None
        self.assertIsNone(self.send(0x84))

    def test_min_size_nccalcsize_and_hit_test(self):
        self.window.setMinimumSize(300, 200)
        limits = frameless.MinMaxInfo()
        self.assertEqual(self.send(0x24, ctypes.addressof(limits)), (True, 0))
        self.assertEqual((limits.minTrackSize.x, limits.minTrackSize.y), (300, 200))
        rect = wt.RECT(-8, -8, 2000, 1100)
        self.assertEqual(self.send(0x83, ctypes.addressof(rect)), (True, 0))
        self.assertEqual(rect.left, -8)  # not maximized: untouched

        def monitor_info(_, pointer):
            pointer._obj.work = wt.RECT(0, 0, 1920, 1040)
            return 1
        self.user.IsZoomed.return_value = 1
        self.user.GetMonitorInfoW.side_effect = monitor_info
        self.user.MonitorFromRect.return_value = 3
        self.send(0x83, ctypes.addressof(rect))
        self.assertEqual((rect.left, rect.top, rect.right, rect.bottom), (0, 0, 1920, 1040))
        self.assertEqual(self.send(0x84, self.at(QtCore.QPoint(1, 1))), (True, 13))

    def test_non_client_click_on_maximize_presses_and_clicks(self):
        button = self.controls.max_button
        at = self.at(self.center(button))
        clicks = []
        button.clicked.disconnect()
        button.clicked.connect(lambda: clicks.append(1))
        self.assertIsNone(self.send(0xA0, at))
        self.assertTrue(button.native_hover)
        self.user.TrackMouseEvent.assert_called_once()
        self.assertEqual(self.send(0xA1, at), (True, 0))
        self.assertIs(self.frame.pressed, button)

        def cursor(point):
            def fill(pointer):
                pointer._obj.x, pointer._obj.y = point.x(), point.y()
            return fill
        self.user.GetCursorPos.side_effect = cursor(QtCore.QPoint(300, 200))
        self.assertEqual(self.send(0x200), (True, 0))
        self.assertFalse(button.isDown())
        self.user.GetCursorPos.side_effect = cursor(self.center(button))
        self.send(0x200)
        self.assertTrue(button.isDown())
        self.assertEqual(self.send(0x202), (True, 0))
        self.assertEqual(clicks, [1])
        self.assertIsNone(self.frame.pressed)
        self.assertFalse(button.native_hover)

        self.send(0xA1, at)
        self.send(0x215)  # capture lost: released without clicking twice for ReleaseCapture
        self.assertIsNone(self.frame.pressed)
        self.frame.hover(button)
        self.assertIsNone(self.send(0x2A2))
        self.assertIsNone(self.frame.hovered)

    def test_placement_round_trip(self):
        def get(_, pointer):
            pointer._obj.normal = wt.RECT(1, 2, 301, 202)
            pointer._obj.showCmd = 3
            return 1
        self.user.GetWindowPlacement.side_effect = get
        settings = Settings()
        self.frame.save(settings)
        self.assertEqual(settings, {"normalBounds": [1, 2, 301, 202], "maximized": True})
        applied = []
        self.user.SetWindowPlacement.side_effect = lambda _, p: applied.append(
            (p._obj.normal.right, p._obj.showCmd))
        self.frame.restore(settings)
        self.assertEqual(applied, [(301, 3)])
        for bad in (None, [1, 2], ["a", 0, 1, 1], [5, 5, 1, 1]):
            self.frame.restore(Settings(normalBounds=bad))
        self.assertEqual(len(applied), 1)
        self.user.GetWindowPlacement.side_effect = lambda *a: 0
        empty = Settings()
        self.frame.save(empty)
        self.assertEqual(empty, {})

    def test_install_needs_windows_and_successful_native_calls(self):
        self.assertFalse(NativeFrame(self.window).install())  # offscreen platform
        user, dwm = MagicMock(), MagicMock()
        dwm.DwmExtendFrameIntoClientArea.return_value = 0
        user.SetWindowLongW.return_value = 1
        fake = lambda name, **kw: user if name == "user32" else dwm
        with patch.object(frameless.QApplication, "platformName", return_value="windows"), \
                patch.object(frameless.sys, "platform", "win32"), patch.object(ctypes, "WinDLL", fake):
            frame = NativeFrame(self.window)
            user.SetWindowPos.return_value = 1
            self.assertTrue(frame.install())
            self.assertIsNotNone(frame.hwnd)
            user.SetWindowPos.return_value = 0
            self.assertFalse(frame.install())
            self.assertIsNone(frame.hwnd)
            dwm.DwmExtendFrameIntoClientArea.return_value = -1
            self.assertFalse(frame.install())
            user.SetWindowLongW.return_value = 0
            with patch.object(ctypes, "get_last_error", return_value=5):
                self.assertFalse(frame.install())


if __name__ == "__main__":
    unittest.main()
