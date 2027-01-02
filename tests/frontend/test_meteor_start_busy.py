"""A detect request dropped because the controller is busy must not leave the Meteors page "working"."""
import os
import tempfile
import time
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt5 import QtWidgets


class MeteorStartBusyTest(unittest.TestCase):
    def test_dropped_request_resets_the_page(self):
        with tempfile.TemporaryDirectory() as folder:
            os.environ["METEOR_CONFIG_HOME"] = os.environ["METEOR_CACHE_ROOT"] = folder
            app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
            from meteorcraft_ui.app import ProjectController
            from meteorcraft_ui.application.session import ProjectSession
            from meteorcraft_ui.ui.window import MainWindow

            window = MainWindow()
            controller = ProjectController(ProjectSession(Path(__file__).resolve().parents[2]), window)
            page = window._meteors
            self.assertTrue(controller.recovery._start(lambda: time.sleep(.3), lambda value, error: None))
            page._start("meteor_detect", page.detect_requested)  # the auto-snapshot is running
            while controller.recovery.running:
                app.processEvents()
            for _ in range(50):
                app.processEvents()
            self.assertFalse(page.working)
            self.assertIsNone(controller.processing.worker)
            controller.recovery._timer.stop()
            window.allow_close = True
            window.close()


if __name__ == "__main__":
    unittest.main()
