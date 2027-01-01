"""StitchController and LocalComposition on a real project, with the Hugin render replaced by tiny files."""
import os
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import tifffile
from PyQt5 import QtCore, QtGui, QtWidgets

from meteor_align import desktop_stitch, storage
from meteor_align.repeated_views import RedundantFrames
from meteorcraft_ui import stitching
from meteorcraft_ui.backend.preparation import panorama_mode
from meteorcraft_ui.ui import stitch_export_dialog
import test_stitch_photo_list as photo


class Harness(photo.StitchPhotoListTests):
    test_flags_persist_and_follow_the_selection = None  # only its setUp and helpers are reused
    projection_line = "p f2 w96 h64 v90"
    mode = "local"

    def setUp(self):
        super().setUp()
        self.session.set_panorama_mode(self.mode)
        self.controller._refresh()
        self.stitch = self.controller.stitching
        self.stitch.overview_timer.setInterval(10**6)

    def fake_render(self, colour_outliers=()):
        def fake(paths, mode, projection, work, progress, cancelled, *, on_composition_frame=None, **kwargs):
            tiff, png, pto = work / "out.tif", work / "out.png", work / "out.pto"
            pixels = np.full((64, 96, 4), 65535, np.uint16)
            pixels[..., :3] = np.linspace(1000, 60000, 96, dtype=np.uint16)[None, :, None]
            tifffile.imwrite(tiff, pixels, photometric="rgb", extrasamples="unassalpha", iccprofile=self.profile)
            image = QtGui.QImage(96, 64, QtGui.QImage.Format_RGB32)
            image.fill(QtCore.Qt.blue)
            image.save(str(png))
            lines = [self.projection_line]
            lines += [f'i w96 h64 f0 v60 r0 p0 y{i * 20 - 20} n"{path.as_posix()}"' for i, path in enumerate(paths)]
            lines += [f"c n{i} N{i + 1} x1 y1 X1 Y1 t0" for i in range(len(paths) - 1)]
            pto.write_text("\n".join(lines) + "\n", encoding="utf-8")
            composition = desktop_stitch._saved_composition(
                SimpleNamespace(pto=pto, wrap=False), np.array([[0, 0], [96, 64]]), [[96, 64]] * len(paths))
            progress("匹配同名点并求解")
            if on_composition_frame:
                on_composition_frame(np.zeros((8, 8, 4), np.uint8))
                on_composition_frame(None)
            return dict(source_profile_name="sRGB", alignment=pto, tiff=tiff, image=png, projection=projection,
                        composition=composition, native_size=(96, 64), used_proxy_matches=True,
                        colour_outliers=list(colour_outliers))
        return fake

    def run_preview(self, fake=None):
        with patch.object(desktop_stitch, "render_preview", fake or self.fake_render()):
            self.stitch.start()
            self.wait(lambda: not self.controller.busy and self.stitch.worker is None)

    def reopen(self):
        self.session.save()
        path = self.session.path
        self.session.close()
        self.stitch.view_key = self.stitch.geometry_key = None
        self.session.open(path)
        self.controller._refresh()

    def saved(self):
        return self.session.project["meteorcraft_ui"]["stitch_preview"]


class PreviewTests(Harness):
    def test_success_saves_solution_and_preview_and_survives_reopen(self):
        self.run_preview()
        self.assertEqual(self.stitch.outcome[0], "检查底图预览")
        self.assertEqual(self.stitch.native_size, (96, 64))
        solution = self.session.project["meteorcraft_ui"]["camera_solution"]
        self.assertEqual(solution["solver"], stitching._SOLVER)
        self.assertEqual(sha256(self.stitch.alignment).hexdigest(), solution["sha256"])
        self.assertEqual(self.saved()["mode"], "local")
        composition = self.stitch.composition
        self.reopen()
        self.assertEqual(self.stitch.composition, composition)
        self.assertIsNotNone(self.stitch.alignment)
        self.assertIn("已恢复工程预览 · 96 × 64 像素", self.stitch.outcome[1])
        self.assertTrue(self.window._panorama.export_button.isEnabled())

    def test_redundant_photos_are_left_out_unticked_and_explained(self):
        fake, calls = self.fake_render(), []
        def once(paths, *args, **kwargs):
            calls.append(len(paths))
            if len(calls) == 1:
                raise RedundantFrames("overlap", [1])
            return fake(paths, *args, **kwargs)
        before = stitching._selection(self.session.project)
        self.run_preview(once)
        kept = stitching._selection(self.session.project)
        self.assertEqual(calls, [len(before), len(before) - 1])
        self.assertEqual(kept, before[:1] + before[2:])
        self.assertEqual(self.stitch.outcome[0], "检查底图预览")
        self.assertIsNotNone(self.stitch.composition)
        dropped = next(row for row in self.session.project["sources"] if Path(row["path"]) == before[1])
        self.assertFalse(dropped["base_enabled"])
        self.assertIn(before[1].stem, self.stitch._display_outcome()[1])
        self.reopen()
        self.assertIsNotNone(self.stitch.composition)
        self.assertIn(before[1].stem, self.stitch._display_outcome()[1])

    def test_reset_forgets_the_saved_solve_and_stitches_afresh(self):
        self.run_preview()
        before = self.saved()
        answer = patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.Cancel)
        with answer:
            self.stitch.reset()
        self.assertEqual(self.saved(), before)
        self.assertFalse(self.controller.busy)

        seen = []
        fake = self.fake_render()
        def recording(*args, **kwargs):
            seen.append((kwargs["alignment"], self.session.project["meteorcraft_ui"].get("stitch_preview")))
            return fake(*args, **kwargs)
        with patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.Yes), \
                patch.object(desktop_stitch, "render_preview", recording):
            self.window._panorama.reset_button.click()
            self.wait(lambda: not self.controller.busy and self.stitch.worker is None)
        self.assertEqual(seen, [(None, None)])  # no saved poses, colour or preview reach the new run
        self.assertIn("camera_solution", self.session.project["meteorcraft_ui"])

    def test_shadow_fix_box_on_stitch_page_is_the_saved_setting(self):
        from meteor_align import raw_workspace
        self.run_preview()
        box = self.window._panorama.shadow_box
        self.addCleanup(raw_workspace.set_fix_shadows, raw_workspace.fix_shadows())
        self.assertFalse(box.isHidden())
        box.click()
        self.assertEqual(raw_workspace.fix_shadows(), box.isChecked())
        raw_workspace.set_fix_shadows(not box.isChecked())  # changed on the Settings page
        self.stitch.refresh(self.session.project)
        self.assertEqual(box.isChecked(), raw_workspace.fix_shadows())

    def test_quick_solver_box_turns_the_solver_off(self):
        from meteor_align import fast_geometry
        self.run_preview()
        box = self.window._panorama.quick_solver_box
        self.addCleanup(fast_geometry.set_disabled, fast_geometry.disabled())
        self.assertFalse(box.isHidden())
        box.click()
        self.assertEqual(fast_geometry.disabled(), box.isChecked())
        with patch.object(fast_geometry, "disabled", return_value=True), patch.object(fast_geometry, "_read") as read:
            self.assertFalse(fast_geometry.solve("unused.pto", "unused.pto"))
        read.assert_not_called()

    def test_failed_render_reports_error_and_keeps_nothing(self):
        def broken(*args, **kwargs):
            raise RuntimeError("匹配失败")
        self.run_preview(broken)
        self.assertEqual(self.stitch.outcome, ("预览未完成", "匹配失败"))
        self.assertIsNone(self.stitch.composition)
        self.assertNotIn("stitch_preview", self.session.project["meteorcraft_ui"])

    def test_cancel_discards_the_result(self):
        fake = self.fake_render()
        def cancelling(*args, **kwargs):
            self.stitch.worker.cancelled.set()
            return fake(*args, **kwargs)
        self.run_preview(cancelling)
        self.assertEqual(self.stitch.outcome[0], "预览已停止")
        self.assertIsNone(self.stitch.composition)

    def test_cancel_button_marks_the_running_worker(self):
        self.stitch.worker = SimpleNamespace(cancelled=stitching.Event())
        self.controller.tasks.begin("stitch_preview")
        self.stitch.cancel()
        self.assertTrue(self.stitch.worker.cancelled.is_set())
        self.stitch.progress("忽略")  # a cancelled worker reports nothing more
        self.assertNotEqual(self.stitch.page.hint.text(), "忽略")
        self.stitch.worker = None
        self.controller.tasks.finish({"state": "cancelled", "message": ""})

    def test_result_for_changed_materials_is_stale(self):
        fake = self.fake_render()
        def changing(*args, **kwargs):
            self.stitch.job_key = None
            return fake(*args, **kwargs)
        self.run_preview(changing)
        self.assertEqual(self.stitch.outcome, ("素材已变化", "请重新生成预览。"))

    def test_originals_changed_just_before_start_is_refused(self):
        self.stitch.refresh(self.session.project)
        with patch.object(stitching, "_signature", side_effect=[self.stitch.geometry_key[1], ()]):
            self.stitch.start()
        self.assertIsNone(self.stitch.worker)
        self.assertFalse(self.controller.busy)

    def test_second_render_reuses_the_saved_solution(self):
        self.run_preview()
        alignment = self.stitch.alignment
        seen = {}
        fake = self.fake_render()
        def spy(*args, **kwargs):
            seen["previous"] = kwargs["alignment"].read_bytes()
            return fake(*args, **kwargs)
        with patch.object(desktop_stitch, "_validate_alignment"):
            self.run_preview(spy)
        self.assertEqual(seen["previous"], alignment)

    def test_invalid_saved_solution_is_dropped_with_a_notice(self):
        self.run_preview()
        worker = stitching.StitchWorker(stitching._selection(self.session.project), "local", "auto",
                                        b"broken", self.window)
        worker.project_path = self.session.path
        messages, seen = [], {}
        worker.progress.connect(messages.append)
        fake = self.fake_render()
        def spy(*args, **kwargs):
            seen["previous"] = kwargs["alignment"]
            return fake(*args, **kwargs)
        with patch.object(desktop_stitch, "render_preview", spy):
            worker.run()
        self.assertEqual(worker.error, "")
        self.assertIsNone(seen["previous"])
        self.assertFalse(worker.reused_alignment)
        self.assertIn("已保存的相机解无效，正在重新匹配原片", messages)

    def test_worker_rejects_unreadable_preview_and_replays_saved_geometry(self):
        self.run_preview()
        paths = stitching._selection(self.session.project)
        worker = stitching.StitchWorker(paths, "local", "auto", None, self.window)
        worker.project_path = self.session.path
        fake = self.fake_render()
        def unreadable(*args, **kwargs):
            result = fake(*args, **kwargs)
            result["image"].write_bytes(b"not an image")
            return result
        with patch.object(desktop_stitch, "render_preview", unreadable):
            worker.run()
        self.assertEqual(worker.error, "无法读取生成的预览。")

        def rebuild(paths, composition, work, progress, cancelled, seams):
            tiff, png = work / "a.tif", work / "a.png"
            tiff.write_bytes(b"pixels")
            QtGui.QImage(4, 2, QtGui.QImage.Format_RGB32).save(str(png))
            return tiff, png
        worker = stitching.StitchWorker(paths, "local", "auto", None, self.window)
        worker.project_path = self.session.path
        worker.replay_geometry = b"composition", (96, 64), "sRGB"
        with patch.object(desktop_stitch, "rebuild_preview_seams", rebuild):
            worker.run()
        self.assertEqual((worker.error, worker.preview_tiff, worker.chosen, worker.reused_alignment),
                         ("", b"pixels", "auto", True))

    def test_preview_percent_and_progress_text(self):
        self.assertEqual(stitching._preview_percent("原片精配 1/2", 1), 31)
        self.assertEqual(stitching._preview_percent("原片精配", 90), 90)
        self.assertEqual(stitching._preview_percent("unknown", 7), 7)

    def test_selection_and_saved_alignment_reject_tampering(self):
        self.run_preview()
        project = self.session.project
        signatures = self.stitch.geometry_key[1]
        self.assertEqual(stitching._saved_alignment(project, signatures), self.stitch.alignment)
        self.assertIsNone(stitching._saved_alignment(project, signatures[:1]))
        for change in ({"pto": "***"}, {"sha256": "0"}, {"solver": "other"}):
            broken = {"meteorcraft_ui": {"camera_solution":
                      dict(project["meteorcraft_ui"]["camera_solution"], **change)}}
            self.assertIsNone(stitching._saved_alignment(broken, signatures), change)


class RestoreTests(Harness):
    def setUp(self):
        super().setUp()
        self.run_preview()

    def test_changed_original_suspends_restoring(self):
        source = Path(self.session.project["sources"][0]["path"])
        tifffile.imwrite(source, np.zeros((64, 98, 3), np.uint8), photometric="rgb")
        self.reopen()
        self.assertEqual(self.stitch.outcome[0], "请检查底图原片")
        self.assertIsNone(self.stitch.composition)

    def test_missing_original_shows_plain_preview(self):
        Path(self.session.project["sources"][0]["path"]).unlink()
        self.reopen()
        self.assertIn("当前显示已保存的普通预览", self.stitch.outcome[1])
        self.assertIsNone(self.stitch.composition)
        self.assertIsNotNone(self.window._panorama.view._source_image)

    def test_tampered_preview_file_is_not_restored(self):
        for key in ("image_signature",):
            asset = Path(self.saved()[key][0])
            asset.write_bytes(asset.read_bytes() + b"x")
        self.reopen()
        self.assertIsNone(self.stitch.composition)
        self.assertIsNone(self.stitch.preview_tiff)

    def test_loupe_without_seams_says_so(self):
        with patch.object(storage, "save_config"):
            self.window._panorama.loupe_enabled.setChecked(True)
        record = dict(self.saved())
        record.pop("preview_ownership", None)
        self.session.store_stitch_preview(record)
        with patch("meteor_align.preview_seams.PreviewSeams.restore", return_value=None):
            self.stitch.view_key = None
            self.stitch.refresh(self.session.project)
        self.assertIn("圆镜暂不可用", self.stitch.outcome[1])


class ControlTests(Harness):
    def test_mode_change_is_deferred_while_recovery_captures(self):
        index = self.window._panorama.mode.findData("surround")
        self.controller.busy = True
        with patch.object(self.controller.recovery, "capturing", True):
            self.stitch.set_mode(index)
        self.assertEqual(panorama_mode(self.session.project), "local")
        self.controller.busy = False
        self.stitch.flush_mode()
        self.assertEqual(panorama_mode(self.session.project), "surround")
        self.stitch.set_mode(self.window._panorama.mode.findData("local"))
        self.assertEqual(panorama_mode(self.session.project), "local")

    def test_projection_change_rerenders_only_when_solved(self):
        combo = self.window._panorama.projection
        other = next(i for i in range(combo.count()) if combo.itemData(i) != self.stitch.view_key[2])
        with patch.object(self.stitch, "_start_preview") as start:
            self.stitch.set_projection(other)
            start.assert_not_called()
        self.assertEqual(self.stitch.view_key[2], combo.itemData(other))
        self.run_preview()
        another = next(i for i in range(combo.count()) if combo.itemData(i) != self.stitch.view_key[2])
        with patch.object(self.stitch, "_start_preview") as start:
            self.stitch.set_projection(another)
            start.assert_called_once()
            self.stitch.set_projection(another)
            start.assert_called_once()

    def test_setting_toggles_revert_when_they_cannot_be_saved(self):
        for toggle, setter in ((self.window._panorama.loupe_enabled, self.stitch._set_loupe),
                               (self.window._panorama.detail_toggle, self.stitch._set_detail)):
            with QtCore.QSignalBlocker(toggle):
                toggle.setChecked(True)
            with patch.object(storage, "save_config", side_effect=OSError("磁盘已满")), \
                    patch.object(self.window, "show_error") as error:
                setter(True)
            error.assert_called_once_with("磁盘已满")
        self.assertFalse(self.window._panorama.loupe_enabled.isChecked())
        with patch.object(storage, "save_config") as save, patch.object(self.stitch.detail, "set_enabled") as enable:
            self.stitch._set_detail(False)
            self.stitch._set_loupe(False)
        enable.assert_called_once_with(False)
        self.assertEqual([call.args[0] for call in save.call_args_list],
                         [{"wheel_detail": False}, {"press_loupe": False}])

    def test_detail_and_loupe_context(self):
        self.assertIsNone(self.stitch._detail_context())
        self.assertIsNone(self.stitch._loupe_context())
        self.assertRaisesRegex(ValueError, "圆镜接缝", self.stitch._loupe_renderer, None, None, None)
        self.run_preview()
        composition, size, paths = self.stitch._detail_context()
        self.assertEqual((size, len(paths)), ((96, 64), 3))
        self.stitch.preview_seams = SimpleNamespace(owners=1, renderer=lambda *a: a)
        with patch.object(self.stitch.page.loupe_enabled, "isChecked", return_value=True):
            self.assertEqual(self.stitch._loupe_context()[1], (96, 64))
        self.assertEqual(self.stitch._loupe_renderer(1, 2, 3), (1, 2, 3))

    def test_display_outcome_lists_colour_outliers(self):
        self.stitch.outcome, self.stitch.colour_outliers = ("标题", "消息"), [{"path": "a/x.tif"}]
        self.assertEqual(self.stitch._display_outcome(), ("标题", "消息 · 色彩异常原片：x"))


class OverviewTests(Harness):
    def setUp(self):
        super().setUp()
        self.run_preview()
        self.stitch.native_size = (4000, 3000)
        self.window.show_page("panorama") if hasattr(self.window, "show_page") else None
        self.view = self.window._panorama.view

    def refine(self, render):
        with patch.object(desktop_stitch, "export_requirements", return_value=(0, 0)), \
                patch.object(desktop_stitch, "render_export", render), \
                patch.object(self.view, "isVisible", return_value=True):
            self.view._fit = True
            self.stitch._refine_overview()
            self.stitch._refine_overview()  # one refinement at a time
            self.wait(lambda: self.stitch.overview_worker is None)

    def test_overview_replaces_the_preview_and_reports_failures(self):
        def render(paths, composition, size, options, work, png, progress, cancelled):
            image = QtGui.QImage(options["width"], 100, QtGui.QImage.Format_RGB32)
            image.fill(QtCore.Qt.red)
            image.save(str(png))
        self.view._source_image = QtGui.QImage(10, 10, QtGui.QImage.Format_RGB32)
        self.refine(render)
        self.assertGreater(self.view._source_image.width(), 10)
        self.stitch.overview_timer.stop()
        self.view._source_image = QtGui.QImage(10, 10, QtGui.QImage.Format_RGB32)
        self.refine(lambda *a: None)
        self.assertIn("无法读取高清总览", self.stitch.page.status.toolTip())
        self.stitch._stop_overview()
        self.assertFalse(self.stitch.overview_timer.isActive())

    def test_outdated_overview_is_requeued_not_shown(self):
        worker = stitching.OverviewWorker(self.stitch)
        worker.key, worker.error, worker.image = None, "", None
        self.stitch.overview_worker = worker
        self.stitch._overview_ready()
        self.assertTrue(self.stitch.overview_timer.isActive())
        self.assertIsNone(self.stitch.overview_worker)


class RotationTests(Harness):
    mode = "surround"
    projection_line = "p f4 w96 h64 v360"

    def test_rotation_before_a_preview_only_stores_the_angle(self):
        self.window._panorama.rotation.setValue(30.)
        self.stitch._rotate()
        self.assertEqual(self.session.project["meteorcraft_ui"]["projection_preferences"]["framing"]["rotation"], 30.)

    def rotate(self, side_effect=None):
        def rotated(folder, pixels, geometry, size, delta, scale):
            if side_effect:
                raise side_effect
            path = folder / "rotated.tif"
            path.write_bytes(pixels)
            return path, geometry, tuple(size)
        self.window._panorama.rotation_slider.setValue(0)
        with patch("meteor_align.surround_framing.rotated_preview", rotated):
            self.stitch._slide(250)

    def test_rotating_a_preview_stores_the_rotated_record(self):
        self.run_preview()
        composition = self.stitch.composition
        self.rotate()
        self.assertEqual(self.stitch.view_key[3], 25.)
        self.assertEqual(self.saved()["rotation"], 25.)
        self.assertEqual(self.saved()["rotation_origin"]["stitch_geometry"]["sources"],
                         self.saved()["stitch_geometry"]["sources"])
        self.assertEqual(self.stitch.composition, composition)
        self.reopen()
        self.assertEqual(self.stitch.view_key[3], 25.)
        self.assertIsNotNone(self.stitch.frame_base)

    def test_failed_rotation_restores_the_old_angle(self):
        self.run_preview()
        with patch.object(self.window, "show_error") as error:
            self.rotate(ValueError("旋转失败"))
        error.assert_called_with("旋转失败")
        self.assertEqual(self.stitch.view_key[3], 0.)
        self.assertEqual(self.window._panorama.rotation.value(), 0.)


class ExportTests(Harness):
    def setUp(self):
        super().setUp()
        self.run_preview()
        self.target = self.folder / "pano"

    def choose(self, target, accepted=True, fmt="tiff"):
        dialog = Mock(work_parent=None)
        dialog.exec_.return_value = QtWidgets.QDialog.Accepted if accepted else QtWidgets.QDialog.Rejected
        dialog.options.return_value = dict(format=fmt, bits=16, color="source")
        with patch.object(stitch_export_dialog, "StitchExportDialog", return_value=dialog), \
                patch.object(QtWidgets.QFileDialog, "getSaveFileName", return_value=(target, "")), \
                patch.object(self.stitch, "start_export") as start, \
                patch.object(self.window, "show_error") as error:
            self.stitch.choose_export()
        return start, error

    def test_destination_gets_the_format_extension_or_is_refused(self):
        start, _ = self.choose(str(self.target))
        self.assertEqual(start.call_args.args[0], self.target.with_suffix(".tif"))
        start, error = self.choose(str(self.target) + ".png")
        start.assert_not_called()
        self.assertIn("扩展名", error.call_args.args[0])
        self.assertFalse(self.choose("")[0].called)
        self.assertFalse(self.choose(str(self.target), accepted=False)[0].called)

    def test_export_without_composition_asks_for_a_preview(self):
        self.stitch.composition = None
        with patch.object(self.stitch, "refresh"), patch.object(self.window, "show_error") as error:
            self.stitch.choose_export()
            self.stitch.start_export(self.target, {})
        self.assertEqual(error.call_count, 2)
        self.assertFalse(self.controller.busy)

    def export(self, published, cancelled=False, error=""):
        def run(worker):
            worker.published, worker.error = published, error
            if cancelled:
                worker.cancelled.set()
        with patch.object(stitching.StitchExportWorker, "run", run):
            self.stitch.start_export(self.target.with_suffix(".tif"), dict(format="tiff"))
            self.stitch.progress("写入", 50)
            self.wait(lambda: self.stitch.worker is None)
        self.assertFalse(self.controller.busy)
        return self.stitch.outcome

    def test_export_outcomes(self):
        self.assertEqual(self.export(True)[0], "全景图已导出")
        self.assertEqual(self.export(False, cancelled=True)[0], "导出已停止")
        self.assertEqual(self.export(False, error="没有空间"), ("导出未完成", "没有空间"))

    def test_task_refusal_leaves_the_controller_idle(self):
        with patch.object(self.controller.tasks, "begin", side_effect=RuntimeError("另一任务正在运行")), \
                patch.object(self.window, "show_error") as error:
            self.stitch.start_export(self.target, {})
        error.assert_called_once_with("另一任务正在运行")
        self.assertIsNone(self.stitch.worker)
        self.assertFalse(self.controller.busy)


class LocalCompositionTests(Harness):
    def setUp(self):
        super().setUp()
        self.run_preview()
        self.local = self.stitch.local
        self.sliders = self.window._panorama.local_sliders
        self.original = self.stitch.composition

    def move(self, name, value):
        slider, factor = self.sliders[name]
        slider.setValue(round(value * factor))

    def test_commit_stores_a_framed_preview_that_reset_undoes(self):
        self.assertIsNotNone(self.local.record)
        self.move("pitch", 5)
        self.assertTrue(self.local.pending)
        self.assertFalse(self.window._panorama.export_button.isEnabled())
        self.local.draw()
        self.local.commit()
        self.assertFalse(self.local.pending)
        record = self.saved()
        self.assertEqual(record["local_framing"]["pitch"], 5)
        self.assertNotEqual(self.stitch.composition, self.original)
        self.assertEqual(self.session.project["meteorcraft_ui"]["projection_preferences"]["pitch"], 5)
        self.reopen()
        self.assertEqual(self.local.values()["pitch"], 5)
        self.local.reset()
        self.assertEqual(self.stitch.composition, self.original)
        self.assertEqual(self.local.values()["pitch"], 0)

    def test_draw_at_default_framing_shows_the_original(self):
        self.move("pitch", 5)
        self.move("pitch", 0)
        with patch.object(self.stitch.page.view, "replace_framed_image") as replace:
            self.local.draw()
        self.assertIs(replace.call_args.args[0], self.local.origin[3])

    def test_failed_commit_restores_the_saved_framing(self):
        self.move("pitch", 5)
        with patch.object(self.local, "geometry", side_effect=ValueError("无法构图")), \
                patch.object(self.window, "show_error") as error, \
                patch.object(self.window._panorama, "show_detail_error") as detail:
            self.local.draw()
            self.local.commit()
        detail.assert_any_call("无法构图")
        error.assert_called_once_with("无法构图")
        self.assertEqual(self.local.values()["pitch"], 0)
        self.assertFalse(self.local.pending)

    def test_nothing_happens_without_a_change_or_while_busy(self):
        self.local.draw()
        self.local.commit()
        self.controller.busy = True
        self.move("pitch", 5)
        self.local.reset()
        self.assertFalse(self.local.pending)
        self.controller.busy = False


if __name__ == "__main__":
    unittest.main()
