"""When the automatic sky mask fails the user must be able to continue: whole image as sky, or import a mask."""
import os
import tempfile
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import numpy as np
from PyQt5 import QtWidgets

from meteor_align import target_sky


class SkyFailureActionsTest(unittest.TestCase):
    def test_failure_row_offers_whole_sky_and_import(self):
        with tempfile.TemporaryDirectory() as folder:
            os.environ["METEOR_CONFIG_HOME"] = os.environ["METEOR_CACHE_ROOT"] = folder
            app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
            from meteorcraft_ui.app import ProjectController
            from meteorcraft_ui.application.session import ProjectSession
            from meteorcraft_ui.ui.window import MainWindow

            window = MainWindow()
            controller = ProjectController(ProjectSession(Path(__file__).resolve().parents[2]), window)
            page = window._meteors
            for button in (page.sky_whole_button, page.sky_import_button, page.sky_retry_button):
                self.assertTrue(button.isHidden() or page.sky_actions.isHidden())
            controller.reference_actions.sky_masks.status("自动天空遮罩未完成：x", failed=True)
            self.assertFalse(page.sky_actions.isHidden())
            for button in (page.sky_whole_button, page.sky_import_button, page.sky_retry_button):
                self.assertFalse(button.isHidden())
            self.assertFalse(page.sky_import_button.isEnabled())
            self.assertIn("即将推出", page.sky_import_button.text())
            controller.reference_actions._set_busy(False)
            self.assertFalse(page.sky_import_button.isEnabled())
            controller.recovery._timer.stop()
            window.allow_close = True
            window.close()

    def test_applied_mask_reports_success_on_the_meteors_page(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as folder:
            os.environ["METEOR_CONFIG_HOME"] = os.environ["METEOR_CACHE_ROOT"] = folder
            app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
            from meteorcraft_ui.app import ProjectController
            from meteorcraft_ui.application import reference_actions as actions
            from meteorcraft_ui.application.session import ProjectSession
            from meteorcraft_ui.ui.window import MainWindow

            window = MainWindow()
            controller = ProjectController(ProjectSession(Path(__file__).resolve().parents[2]), window)
            ra = controller.reference_actions
            base = {"size": [8, 4], "image_signature": ["sig"], "stitch_geometry": {"k": 1}}
            captured = (object(), None, {actions.META: {actions.FIELD: base}})
            done = []
            with patch.object(ra, "_capture", return_value=captured), \
                 patch.object(ra, "_start", lambda _c, _m, _op, complete: done.append(complete)), \
                 patch("meteorcraft_ui.reference_actions.calibration._check_current"), \
                 patch.object(ra.sky_masks, "publish"), patch.object(controller, "_refresh"):
                ra._whole_sky_mask()
                message = done[0]("mask")
                app.processEvents()
            self.assertFalse(window._meteors.sky_status.isHidden())
            self.assertEqual(window._meteors.sky_status.text(), message)
            controller.recovery._timer.stop()
            window.allow_close = True
            window.close()

    def test_whole_image_mask_is_a_valid_all_sky_matte(self):
        record = {"size": [96, 64], "image_signature": ["sig"], "stitch_geometry": {"k": 1}}
        mask = target_sky.reviewed_mask(record, target_sky.png_bytes(np.full((64, 96), 255, np.uint8)))
        project = {"meteorcraft_ui": {"selected_reference": record, "target_sky_mask": mask}}
        matte = target_sky.load_mask(project)
        self.assertEqual(matte.shape, (64, 96))
        self.assertTrue((matte == 255).all())


if __name__ == "__main__":
    unittest.main()
