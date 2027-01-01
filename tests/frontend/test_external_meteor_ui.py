"""External TIFF adoption, mask lifecycle, candidate review and project persistence."""
import os
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import tifffile
from PIL import ImageCms

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt5 import QtCore, QtWidgets

from meteor_align import auto_target_sky, external_panorama, target_sky
from meteorcraft_ui.app import ProjectController
from meteorcraft_ui.application import reference_actions, relative_tools
from meteorcraft_ui.application.session import ProjectSession
from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui.relative_tools import StitchReviewDialog
from meteorcraft_ui.ui.window import MainWindow
from tests.tempcache import cache_root


def chart_for(record, kind=0):
    width, height = record["size"]
    return dict(kind=kind, center=[(width-1)/2, (height-1)/2], scale=min(width,height)/3,
                size=[width, height], pose=np.eye(3).tolist(), image_signature=record["image_signature"],
                verification=dict(training_stars=40, holdout_stars=12, holdout_median_px=.1, holdout_p95_px=.3))


class ExternalMeteorUiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        root = Path(__file__).resolve().parents[2]
        folder = TemporaryDirectory(dir=cache_root())
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.session = ProjectSession(root)
        self.session.create("external", self.folder)
        self.addCleanup(self.session.close)
        self.path = self.folder / "panorama.tif"
        self.profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        image = np.full((96,96,4), [50,75,110,255], np.uint8)
        image[60:, :, :3] = (100,65,30)
        image[:, :4, 3] = 0
        tifffile.imwrite(self.path, image, photometric="rgb", extrasamples="unassalpha", iccprofile=self.profile)
        self.record = reference_actions.inspect_image(self.session, self.path)
        self.matte = np.zeros((96,96), np.uint8)
        self.matte[:60,4:] = 255

    def test_premultiplied_external_reference_after_reopening(self):
        rgba = np.full((24, 32, 4), [96, 48, 24, 128], dtype=np.uint8)
        tifffile.imwrite(self.path, rgba, photometric="rgb", extrasamples="assocalpha",
                         compression="packbits", iccprofile=self.profile)
        captured = relative_tools.capture(self.session)
        record = reference_actions.inspect_image(self.session, self.path)
        self.assertTrue(reference_actions.apply(self.session, captured, record))
        self.session.save()
        path = self.session.path
        self.session.close()
        self.session.open(path)
        window = MainWindow()
        controller = ProjectController(self.session, window)
        try:
            saved, preview = controller.reference_actions._read_reference(
                relative_tools.capture(self.session), lambda: False)
            self.assertEqual(saved, record)
            self.assertEqual(preview.pixelColor(12, 10).getRgb(), (191, 96, 48, 128))
        finally:
            controller.recovery._timer.stop()
            controller.reference_actions.sky_masks.stop()
            window.allow_close = True
            window.close()
            window.deleteLater()
            QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)

    def test_seeded_chart_is_kept_once_applied_and_ends_the_need_to_seed(self):
        self.assertTrue(reference_actions.apply(self.session, relative_tools.capture(self.session), self.record))
        frame = self.folder / "frame.tif"
        tifffile.imwrite(frame, np.full((96, 96, 3), 1200, np.uint16), photometric="rgb", iccprofile=self.profile)
        self.session.apply_material_import(self.session.scan_materials([frame]), "meteor", self.session.material_token)
        captured = relative_tools.capture(self.session)
        source = relative_tools.source_for(captured[2], relative_tools.capture(self.session)[2]["sources"][0]["id"])
        self.assertTrue(relative_tools.needs_seed(captured[2], source))
        binding = relative_tools.RelativeBackend(self.session._backend).project.binding(
            source["path"], relative_tools.reference_for(captured[2]))
        chart = chart_for(self.record, 4)
        with patch("meteor_align.external_panorama.chart_from_pairs", return_value=chart) as seeded:
            result = relative_tools.seed_result(self.session, captured, source["id"], binding, [[[1, 2]], [[3, 4]]],
                                                lambda: False)
        self.assertEqual(seeded.call_args.args[2:4], ([[1, 2]], [[3, 4]]))
        self.assertNotIn("external_chart", relative_tools.capture(self.session)[2]["meteorcraft_ui"]["selected_reference"])
        with self.session.edit():
            self.assertTrue(relative_tools.apply(self.session, captured, *result))
        after = relative_tools.capture(self.session)[2]
        self.assertEqual(after["meteorcraft_ui"]["selected_reference"]["external_chart"], chart)
        self.assertFalse(relative_tools.needs_seed(after, source))
        anchored = {**captured[2], "groups": [{"id": source.get("group_id"), "anchor_id": source["id"]}]}
        self.assertFalse(relative_tools.needs_seed(anchored, source))

    def test_align_mode_is_kept_on_the_base_and_makes_earlier_alignments_stale(self):
        from meteor_align.stitch_meteor import base_identity
        self.assertTrue(reference_actions.apply(self.session, relative_tools.capture(self.session), self.record))
        field = lambda: relative_tools.capture(self.session)[2]["meteorcraft_ui"]["selected_reference"]
        default = base_identity(field(), None, [])
        self.assertEqual(default, base_identity(self.record, None, []))   # no key written for auto: old projects stay current
        self.assertTrue(reference_actions.set_align_mode(self.session, relative_tools.capture(self.session), "stars"))
        self.assertEqual(field()["external_align_mode"], "stars")
        self.assertNotEqual(base_identity(field(), None, []), default)
        self.assertFalse(reference_actions.set_align_mode(self.session, relative_tools.capture(self.session), "stars"))
        with self.assertRaises(ValueError):
            reference_actions.set_align_mode(self.session, relative_tools.capture(self.session), "sometimes")
        self.assertTrue(reference_actions.set_align_mode(self.session, relative_tools.capture(self.session), "auto"))
        self.assertNotIn("external_align_mode", field())
        self.assertEqual(base_identity(field(), None, []), default)

    def test_gives_up_on_a_panorama_after_three_failed_fits(self):
        self.assertTrue(reference_actions.apply(self.session, relative_tools.capture(self.session), self.record))
        frames = [self.folder / f"frame{index}.tif" for index in range(5)]
        for index, path in enumerate(frames):
            tifffile.imwrite(path, np.full((96, 96, 3), 1200 + index, np.uint16), photometric="rgb",
                             iccprofile=self.profile)
        self.session.apply_material_import(self.session.scan_materials(frames), "meteor", self.session.material_token)
        with patch("meteor_align.external_panorama.camera_chart", return_value=None), \
                patch("meteor_align.external_panorama.solve",
                      side_effect=external_panorama.NoProjection("no fit")) as solve:
            project, _, outcomes = relative_tools.solve(self.session, relative_tools.capture(self.session),
                                                        None, lambda: False)
        self.assertEqual(solve.call_count, 3)
        self.assertEqual(len(outcomes), 5)
        errors = [source["error"] for source in project["sources"]]
        self.assertEqual(errors[:3], ["no fit"] * 3)
        self.assertTrue(all("3" in error for error in errors[3:]), errors)

    def test_ai_mask_route_alpha_and_manual_binding(self):
        record = self.record
        posterior = np.zeros((320,320), np.float32)
        posterior[:200] = 1
        with patch.object(auto_target_sky, "_predict", return_value=posterior):
            matte, flags = auto_target_sky.generate(record, lambda: False)
        self.assertEqual((matte[20,25], matte[85,25], matte[10,0]), (255,0,0))
        project = dict(meteorcraft_ui=dict(selected_reference=record,
                                           target_sky_mask=target_sky.automatic_mask(record, matte, flags)))
        self.assertTrue(target_sky.matches(project))
        record["external_chart"] = chart_for(record, 4)
        self.assertFalse(target_sky.matches(project))
        evidence = np.where(self.matte != 0, .999, .001).astype(np.float32)
        with patch.object(auto_target_sky, "_radial", return_value=(evidence,evidence,evidence,
                          np.full_like(matte, 2))) as radial:
            matte, flags = auto_target_sky.generate(record, lambda: False)
        radial.assert_called_once()
        project["meteorcraft_ui"]["target_sky_mask"] = target_sky.automatic_mask(record, matte, flags)
        np.testing.assert_array_equal(target_sky.load_mask(project), matte)
        project["meteorcraft_ui"]["target_sky_mask"] = target_sky.reviewed_mask(record, target_sky.png_bytes(self.matte))
        del record["external_chart"]
        self.assertTrue(target_sky.matches(project))
        record["image_signature"] = ["different", 1, 2]
        self.assertFalse(target_sky.matches(project))

    def test_panorama_import_background_retry_review_and_reopen(self):
        self.session.set_last_page("meteors")
        window = MainWindow()
        controller = ProjectController(self.session, window)
        page = window._meteors
        actions = controller.reference_actions
        masks = actions.sky_masks
        controller.recovery._timer.stop()

        def wait(condition):
            deadline = time.monotonic() + 15
            while not condition() and time.monotonic() < deadline:
                self.app.processEvents()
                time.sleep(.005)
            self.assertTrue(condition(), page.sky_status.text())

        try:
            controller._refresh()
            window.show()
            with patch.object(auto_target_sky, "generate", side_effect=(
                    ValueError("天空证据不足"), (self.matte, np.zeros_like(self.matte)))) as generate:
                self.assertEqual(page.action_state(), (
                    "前往全景底图", True, "请先在全景底图页拼接底图，或导入全景或单张照片（TIFF、RAW 或 JPG）作为底图。",
                ))
                self.assertTrue(page.reference_button.isHidden())
                self.assertEqual({action.text() for action in actions.menu.actions()}, {
                    "重新进行星点对齐", "查看共同底图…", "导入共同底图天球模型…", "外部全景对星方式",
                })
                self.assertTrue(page.canvas.go_panorama.isVisible())
                page.canvas.go_panorama.click()
                self.assertEqual(window.current_page, "panorama")
                window._navigate("meteors")
                primary = page.inspector.action if page.inspector.action.isVisible() else page.compact_action
                self.assertTrue(primary.isVisible())
                with patch.object(QtWidgets.QFileDialog, "getOpenFileName", return_value=(str(self.path), "")) as picker:
                    primary.click()
                    self.assertEqual(window.current_page, "panorama")
                    picker.assert_not_called()
                    window._panorama.external_import.click()
                    picker.assert_called_once()
                wait(lambda: masks.failed is not None and not controller.busy)
                self.assertEqual(self.session.project["sources"], [])
                self.assertNotIn("reference_astrometry", self.session.project)
                self.assertEqual(self.session.project["meteorcraft_ui"]["selected_reference"]["image"], str(self.path))
                window._panorama.skip_ha.click()
                self.assertEqual(window.current_page, "meteors")
                self.assertEqual(page.target_name, self.path.name)
                self.assertFalse(page.canvas.go_panorama.isVisible())
                self.assertEqual(page.reference_button.text(), "底图与对齐…")
                self.assertTrue(page.reference_button.isEnabled())
                self.assertFalse(actions.align.isEnabled())
                self.assertTrue(actions.view.isEnabled())
                self.assertTrue(actions.model.isEnabled())
                self.assertTrue(page.sky_mask_button.isVisible())
                self.assertEqual(page.action_state()[0], "导入流星照片")
                page.sky_retry_button.click()
                wait(lambda: masks.ready)
                self.assertEqual(generate.call_count, 2)

            manual = self.folder / "sky.png"
            manual.write_bytes(target_sky.png_bytes(self.matte))
            with patch.object(QtWidgets.QFileDialog, "getOpenFileName", return_value=(str(manual), "")):
                page.sky_mask_button.click()
            wait(lambda: not controller.busy)
            self.assertNotIn("origin", self.session.project["meteorcraft_ui"]["target_sky_mask"])

            source_path = self.folder / "frame.tif"
            image = np.full((96,96,3), 1200, np.uint16)
            image[28:30, 18:69] = 62000
            tifffile.imwrite(source_path, image, photometric="rgb", iccprofile=self.profile)
            imported = self.session.apply_material_import(self.session.scan_materials([source_path]),
                                                          "meteor", self.session.material_token)
            source_id, = imported["affected_ids"]
            controller._refresh()
            self.assertEqual(page.action_state()[0], "对齐星点并检测流星")
            self.assertTrue(actions.align.isEnabled())
            chart = chart_for(self.record)
            model = dict(chart=chart, camera=dict(size=chart["size"], kind="rectilinear", focal=chart["scale"],
                         params=[0.]*8, orientation=chart["pose"]), holdout=[])
            trail = [[12,24],[74,24],[74,34],[12,34]]
            with patch("meteor_align.external_panorama.solve", return_value=(model,chart["verification"],chart)), \
                    patch("meteor_align.stitch_meteor.locate_candidates", return_value=[
                        dict(id="trail", source=trail, target=trail, decision="pending")]), \
                    patch("meteorcraft_ui.relative_tools.show_report"):
                page.primary_action()
                wait(lambda: source_id in page.frames and not controller.busy)
            self.session.apply_manual_edit(self.session.create_manual_edit(source_id),
                                           [[[20,70],[60,70],[60,74],[20,74]]])
            controller._refresh()
            self.assertEqual(page.action_state()[0], "检查下一条待确认")

            def review(dialog):
                handle = dialog.editor.handles[0]
                handle.setX(handle.x() + 3)
                dialog.editor.decide("accepted")
                dialog.primary.click()
                self.assertEqual(dialog.target, (source_id, "manual:0"))
                dialog.editor.decide("rejected")
                dialog.primary.click()
                self.assertTrue(dialog.group_complete)
                return dialog.result()

            with patch.object(StitchReviewDialog, "exec_", review):
                page.primary_action()
            preview = self.session.create_processing_request("meteor_preview", settings={
                "source_id": source_id, "candidate_id": "", "view": "composite"})
            self.assertTrue(preview["stitch_group"])
            result = self.session.run_processing_request(preview)
            shown = self.session.apply_processing_result(preview, result)
            self.assertEqual(shown["state"], "completed", shown.get("message"))
            self.assertEqual(shown["pixels"].shape, (96,96,4))
            self.assertEqual(shown["pixels"][1,0,3], 0)
            self.assertGreater(shown["pixels"][28,40,0], shown["pixels"][23,40,0])
            page.view_buttons["composite"].click()
            wait(lambda: controller.meteors.detail_source is not None)
            self.assertEqual(controller.meteors._detail_context(), (None, (96,96), (self.path,)))

            self.assertFalse(reference_actions.apply(self.session, relative_tools.capture(self.session), self.record))
            self.session.save()
            path = self.session.path
            self.session.close()
            self.session.open(path)
            project = self.session.project
            self.assertEqual(project["meteorcraft_ui"]["selected_reference"]["external_chart"], chart)
            auto, added = project["sources"][0]["stitch_alignment"]["candidates"]
            self.assertEqual((auto["decision"], auto["outline"][0]), ("accepted", [15.,24.]))
            self.assertEqual((added["id"], added["decision"]), ("manual:0", "rejected"))
            np.testing.assert_array_equal(target_sky.load_mask(project), self.matte)
        finally:
            masks.stop()
            window.allow_close = True
            window.close()
            window.deleteLater()
            QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
