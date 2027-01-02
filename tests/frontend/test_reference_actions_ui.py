"""ReferenceActions: adopting external and stitched bases, switching to a newer one, masks and models."""
import os
from pathlib import Path
import threading
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import tifffile
from PyQt5 import QtCore, QtWidgets

from meteor_align import geometry_migration, target_sky
from meteorcraft_ui.application import calibration_actions as calibration, reference_actions as actions
import test_stitching_controller as stitching_tests

Files, Box = QtWidgets.QFileDialog, QtWidgets.QMessageBox


class Base(stitching_tests.Harness):
    def setUp(self):
        super().setUp()
        self.reference = self.controller.reference_actions
        self.errors = []
        patch.object(self.window, "show_error", lambda m: m and self.errors.append(m)).start()
        self.addCleanup(patch.stopall)

    def settle(self):
        self.wait(lambda: self.reference.worker is None and not self.controller.busy)
        self.app.processEvents()

    def selected(self):
        return self.session.project["meteorcraft_ui"].get(actions.FIELD)

    def external(self, name="pano"):
        path = self.folder / f"{name}.tif"
        pixels = np.full((64, 128, 3), 90, np.uint8)
        tifffile.imwrite(path, pixels, photometric="rgb", iccprofile=self.profile)
        with patch.object(Files, "getOpenFileName", return_value=(str(path), "")):
            self.reference.choose_reference()
        self.settle()
        return path


class ExternalReferenceTests(Base):
    def test_choose_view_and_menu_state(self):
        with patch.object(Files, "getOpenFileName", return_value=("", "")):
            self.reference.choose_reference()
        self.assertIsNone(self.reference.worker)
        self.reference._update_menu()
        self.assertFalse(self.reference.view.isEnabled())
        path = self.external()
        self.assertEqual(Path(self.selected()["image"]), path.resolve())
        self.assertTrue(self.reference.view.isEnabled())
        seen = {}

        def shown(dialog):
            seen["open"] = self.reference.reference_dialog is dialog
            seen["title"] = dialog.windowTitle()

        with patch.object(QtWidgets.QDialog, "exec_", shown):
            self.reference.view_reference()
            self.settle()
        self.assertEqual(seen, {"open": True, "title": "共同底图"})
        self.assertIsNone(self.reference.reference_dialog)
        self.assertEqual(self.errors, [])

    def test_viewing_a_replaced_file_is_refused(self):
        path = self.external()
        tifffile.imwrite(path, np.zeros((64, 130, 3), np.uint8), photometric="rgb")
        self.reference.view_reference()
        self.settle()
        self.assertIn("已变化", self.errors[-1])

    def test_read_reference_stops_when_cancelled(self):
        self.external()
        captured = self.reference._capture()
        self.assertIsNone(self.reference._read_reference(captured, lambda: True))
        answers = iter([False, True])
        self.assertIsNone(self.reference._read_reference(captured, lambda: next(answers)))

    def test_cancelling_leaves_the_project_untouched(self):
        release = threading.Event()

        def slow(session, path):
            release.wait(30)
            return {}

        with patch.object(actions, "inspect_image", slow), \
                patch.object(Files, "getOpenFileName", return_value=("x.tif", "")):
            self.reference.choose_reference()
            self.assertTrue(self.controller.busy)
            self.reference._show_progress("读取中")
            self.reference.reference_dialog = QtWidgets.QDialog(self.window)
            self.reference.cancel()
            release.set()
            self.settle()
        self.reference.reference_dialog = None
        self.assertIsNone(self.selected())
        self.reference.cancel()

    def test_worker_errors_and_cancelled_apply(self):
        with patch.object(actions, "inspect_image", side_effect=ValueError("不是 TIFF")), \
                patch.object(Files, "getOpenFileName", return_value=("x.tif", "")):
            self.reference.choose_reference()
            self.settle()
        self.assertEqual(self.errors[-1], "不是 TIFF")
        worker = type("W", (), {"cancelled": threading.Event()})()
        worker.cancelled.set()
        self.reference.worker = worker
        self.assertEqual(self.reference._apply(None, {}), "已停止，工程未改动。")
        self.reference.worker = None

    def test_apply_messages_by_model_kind(self):
        worker = type("W", (), {"cancelled": threading.Event()})()
        self.reference.worker = worker
        with patch.object(actions, "apply", return_value=True), patch.object(self.controller, "_refresh"):
            self.assertIn("相对坐标", self.reference._apply(None, {}, {"kind": "relative_panorama_target_v1"}))
            self.assertIn("天球坐标已绑定", self.reference._apply(None, {}, {"kind": "icrs"}))
        with patch.object(actions, "apply", return_value=False):
            self.assertEqual(self.reference._apply(None, {}), "共同底图未变化。")
        self.reference.worker = None

    def test_capture_errors_and_busy(self):
        with patch.object(calibration, "capture", side_effect=ValueError("无底图")):
            self.assertIsNone(self.reference._capture())
        self.assertEqual(self.errors[-1], "无底图")
        with patch.object(self.controller, "_busy", True):
            self.assertIsNone(self.reference._capture())
            self.reference.choose_model()
            self.reference.choose_reference()
            self.reference._import_sky_mask()
            self.reference.view_reference()
            self.reference.choose_generated(open_meteors=True)
        self.assertIn("工程正在处理", self.errors[-1])

    def test_model_import_needs_confirmation(self):
        self.reference.choose_model()  # no external base yet
        self.external()
        record = self.selected()
        applied = []
        with patch.object(actions, "inspect_model", return_value=(record, {"kind": "icrs"})), \
                patch.object(calibration, "model_report", return_value="报告"), \
                patch.object(self.reference, "_apply", side_effect=lambda *a: applied.append(a) or "ok"), \
                patch.object(Files, "getOpenFileName", return_value=("m.json", "")):
            for answer in (Box.Cancel, Box.Yes):
                with patch.object(Box, "question", return_value=answer):
                    self.reference.choose_model()
                    self.settle()
        self.assertEqual(len(applied), 1)
        self.assertEqual(applied[0][2], {"kind": "icrs"})

    def test_sky_mask_import(self):
        self.external()
        masks = self.reference.sky_masks
        with patch.object(Files, "getOpenFileName", return_value=("", "")):
            self.reference._import_sky_mask()
        mask = self.folder / "mask.png"
        mask.write_bytes(b"png")
        published = []
        with patch.object(target_sky, "reviewed_mask", return_value="mask"), \
                patch.object(masks, "publish", lambda active, value: published.append(value)), \
                patch.object(Files, "getOpenFileName", return_value=(str(mask), "")):
            self.reference._import_sky_mask()
            self.settle()
        self.assertEqual(published, ["mask"])

        captured = self.reference._capture()
        other = (captured[0], captured[1], {"meteorcraft_ui": {actions.FIELD: {}}})
        with patch.object(self.reference, "_capture", side_effect=[captured, other]), \
                patch.object(Files, "getOpenFileName", return_value=(str(mask), "")):
            self.reference._import_sky_mask()
        self.assertIn("当前底图已变化", self.errors[-1])


class StitchedReferenceTests(Base):
    def adopt(self, **kwargs):
        self.reference.choose_generated(**kwargs)
        self.settle()

    def test_adoption_without_a_preview_is_refused(self):
        self.reference.choose_generated(open_meteors=True)
        self.assertIn("生成预览", self.errors[-1])

    def test_adopting_the_preview_opens_meteors(self):
        self.run_preview()
        with patch.object(self.window, "_navigate") as navigate:
            self.reference._advance(False)
            self.settle()
        navigate.assert_called_with("meteors")
        self.assertEqual(self.selected()["flavor"], "desktop_stitch")
        self.assertFalse(self.reference.button.icon().isNull())
        with patch.object(self.window, "_navigate") as navigate:
            self.reference._after_adopt(True)
        navigate.assert_called_once_with("ha")
        self.reference._to_export = True
        with patch.object(self.window, "open_export") as export:
            self.reference._after_adopt(False)
        export.assert_called_once_with("B")
        self.assertFalse(self.reference._to_export)
        with patch.object(self.reference, "_preview_signature", ["other"]):
            self.reference.refresh()
            self.assertIsNone(self.reference._preview_signature)

    def test_saved_preview_is_readopted_and_checked(self):
        self.run_preview()
        self.adopt(open_meteors=True)
        self.stitch.preview_tiff = None
        with patch.object(self.stitch, "refresh"):
            saved = self.session.project["meteorcraft_ui"]["generated_reference"]
            self.adopt()
            self.assertEqual(self.errors, [])
            Path(saved["image"]).write_bytes(Path(saved["image"]).read_bytes() + b"x")
            self.adopt()
        self.assertTrue(self.errors)

    def two_bases(self):
        self.run_preview()
        self.adopt(open_meteors=True)
        old = self.selected()
        self.projection_line = "p f2 w96 h64 v80"
        with patch.object(geometry_migration, "equivalent", return_value=False):
            self.run_preview()
            self.controller._refresh()
        return old

    def test_newer_preview_offers_an_update_that_can_be_kept_or_applied(self):
        old = self.two_bases()
        banner = self.window._meteors.base_update
        self.assertFalse(banner.isHidden())
        self.reference._keep_base()
        self.assertTrue(banner.isHidden())
        self.controller._refresh()
        self.assertTrue(banner.isHidden())
        self.assertEqual(self.selected(), old)
        applied = []
        with patch.object(geometry_migration, "migrate", return_value=["rows"]), \
                patch.object(actions, "apply_internal_update",
                             lambda session, captured, new, sources, **kw: applied.append(sources)), \
                patch.object(self.reference, "_confirm_base_change") as confirm, \
                patch.object(self.window, "_navigate") as navigate:
            self.reference.choose_generated(open_meteors=True)
            self.settle()
        self.assertEqual(applied, [["rows"]])
        confirm.assert_called_once_with()
        navigate.assert_called_with("meteors")

    def test_equivalent_geometry_switches_automatically(self):
        self.run_preview()
        self.adopt(open_meteors=True)
        self.projection_line = "p f2 w96 h64 v80"
        with patch.object(geometry_migration, "equivalent", return_value=True), \
                patch.object(geometry_migration, "migrate", return_value=[]), \
                patch.object(actions, "apply_internal_update") as apply, \
                patch.object(self.reference, "_confirm_base_change") as confirm:
            self.run_preview()
            self.controller._refresh()
            self.wait(lambda: apply.called and self.reference.worker is None)
        confirm.assert_not_called()

    def test_confirmation_goes_to_the_visible_page(self):
        for page, widget in (("panorama", self.window._panorama), ("ha", self.window._ha),
                             ("meteors", self.window._meteors), ("materials", None)):
            with patch.object(type(self.window), "current_page", page):
                if widget is None:
                    self.reference._confirm_base_change()
                    continue
                with patch.object(widget, "confirm_base_adoption") as confirm:
                    self.reference._confirm_base_change()
                confirm.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
