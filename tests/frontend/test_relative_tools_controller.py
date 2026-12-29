"""RelativeTools: background relative jobs and material dialogs, with the project actions faked."""
from contextlib import nullcontext
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore, QtWidgets as W

from meteor_align import external_panorama, formal_meteor_export, stitch_meteor, stitch_meteor_layer
from meteorcraft_ui import relative_tools
from meteorcraft_ui.application.relative_tools import ProjectError
from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui import relative_tools as dialogs, stitch_export_dialog


class Controller(QtCore.QObject):
    def __init__(self):
        super().__init__()
        self.session, self.window, self.processing = MagicMock(), MagicMock(), MagicMock()
        self.recovery = SimpleNamespace(capturing=False)
        self.busy = False
        self._refresh = MagicMock()


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = W.QApplication.instance() or W.QApplication([])

    def setUp(self):
        self.controller = Controller()
        self.window, self.session = self.controller.window, self.controller.session
        self.tools = relative_tools.install(self.controller)
        self.project = {"sources": [{"id": "a", "path": "a.tif", "group_id": "g"}],
                        "groups": [{"id": "g", "name": "组"}, {"id": "h", "name": "二"}],
                        "meteorcraft_ui": {"selected_reference": {"flavor": "external"}}}
        self.captured = (object(), Path("C:/p/x.mcproj"), self.project)
        self.actions = self.patched(relative_tools, "actions")
        self.actions.ProjectError = ProjectError
        self.actions.capture.return_value = self.captured
        self.actions.source_for.return_value = self.project["sources"][0]
        self.backend = self.patched(relative_tools, "RelativeBackend").return_value
        self.report = self.patched(relative_tools, "show_report")

    def patched(self, target, name, *args, **kwargs):
        patcher = patch.object(target, name, *args, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def settle(self):
        deadline = time.monotonic() + 30
        while self.tools.worker is not None:
            self.assertLess(time.monotonic(), deadline)
            self.app.processEvents()
            time.sleep(.005)

    def errors(self):
        return [c.args[0] for c in self.window.show_error.call_args_list if c.args[0]]

    def status(self):
        return self.window.set_processing_state.call_args.kwargs.get("message")


class JobTests(Base):
    def test_solve_reports_progress_and_the_result(self):
        def solve(session, captured, group, cancelled, progress, processed_ids, counted):
            progress("匹配中", 1, 2)
            processed_ids.append("a")
            return self.project, {}, [("a", "完成")]
        self.actions.solve.side_effect = solve
        self.window.current_page = "meteors"
        self.tools.solve("a")
        self.assertTrue(self.controller.busy)
        self.settle()
        self.assertFalse(self.controller.busy)
        self.assertEqual(self.actions.solve.call_args.args[2], "g")
        self.window._meteors.select.assert_called_once_with("a")
        self.assertIn("a · 完成", self.report.call_args.args[2])
        self.assertEqual(self.status(), "相对匹配已结束，请检查结果并保存工程。")
        self.window.set_processing_state.assert_any_call(True, 1, 2, message="匹配中")

    def test_external_panorama_quality_is_reported(self):
        chart = {"kind": 2, "verification": {"holdout_stars": 9, "holdout_median_px": .5, "holdout_p95_px": 1.25}}
        self.patched(external_panorama, "verified_chart", return_value=chart)
        message = self.tools._solve_result(self.captured, (self.project, {}, []), [])
        self.assertIn("底图留出星 9 颗", self.report.call_args.args[2])
        self.assertIn("等距柱状展开", self.report.call_args.args[2])
        self.assertIn("相对匹配已结束", message)

    def test_job_errors_and_cancellation(self):
        self.actions.inspect.side_effect = ValueError("没有图层")
        self.tools.export()
        self.settle()
        self.assertEqual(self.errors(), ["没有图层"])
        release = threading.Event()
        self.actions.inspect.side_effect = lambda *a: release.wait(30)
        self.tools.export()
        self.tools.cancel()
        self.assertIn("正在停止", self.status())
        self.tools._progress("忽略", 0, 0)
        release.set()
        self.settle()
        self.assertEqual(self.status(), "相对处理已停止。")
        self.window.set_processing_state.reset_mock()
        self.tools.cancel()  # nothing running
        self.window.set_processing_state.assert_not_called()

    def test_refusals_are_shown_not_raised(self):
        self.controller.busy = True
        for call, args in ((self.tools.solve, (None,)), (self.tools.export, ()), (self.tools.preview, ("a", "m", "t")),
                           (self.tools.edit_stars, ("a",)), (self.tools.set_radiant, ({},)),
                           (self.tools.select_candidate, ("a", "c", True)), (self.tools.restore, ("a",)),
                           (self.tools.edit_group, ("a",)), (self.tools.move, (["a"],)),
                           (self.tools.review_stitch, ("a",))):
            call(*args)
        self.assertEqual(self.errors(), ["请等待当前操作结束。"] * 10)
        with self.assertRaisesRegex(ValueError, "等待"), self.tools._reserve_dialog(self.captured, "x"):
            pass

    def test_radiant_and_candidate_selection(self):
        self.actions.set_radiant.return_value = ("project", "deps")
        self.tools.set_radiant({"ra": 1})
        self.settle()
        self.actions.apply.assert_called_once_with(self.session, self.captured, "project", "deps")
        self.tools.select_candidate("a", "c", False)
        self.actions.set_candidate_selected.assert_called_once_with(self.session, self.captured, "a", "c", False)

    def test_choices_made_during_a_snapshot_show_at_once_and_apply_after_it(self):
        row = {"id": "c", "status": "accepted"}
        self.window._meteors.frames = {"a": {"candidates": [row, {"id": "d", "status": "pending"}]}}
        self.controller.busy = self.controller.recovery.capturing = True
        for source_id, candidate_id, selected in (("a", "c", False), ("a", "d", True), ("a", "c", True), ("a", "c", False)):
            self.tools.select_candidate(source_id, candidate_id, selected)
        self.assertEqual(row["status"], "rejected")
        self.assertEqual(self.errors(), [])
        self.actions.set_candidate_selected.assert_not_called()
        self.controller.busy = self.controller.recovery.capturing = False
        self.actions.set_candidate_selected.side_effect = [ProjectError("轨迹已变化"), None]
        self.tools.flush_choices()
        self.assertEqual([call.args[2:] for call in self.actions.set_candidate_selected.call_args_list],
                         [("a", "c", False), ("a", "d", True)])
        self.controller._refresh.assert_called_once_with()
        self.assertEqual(self.errors(), ["轨迹已变化"])
        self.tools.flush_choices()
        self.controller._refresh.assert_called_once_with()

    def test_preview_shows_the_dialog(self):
        self.actions.preview.return_value = ("pixels", ["a"], {})
        self.patched(relative_tools, "check_dependencies")
        dialog = self.patched(relative_tools, "RelativePreviewDialog")
        self.tools.preview("a", "mode", "标题")
        self.settle()
        dialog.assert_called_once_with(self.window, "标题", "pixels", ["a"])
        dialog.return_value.exec_.assert_called_once_with()

    def test_export_confirms_mode_and_folder(self):
        dialog = self.patched(relative_tools, "ExportDialog").return_value
        folder = self.patched(W.QFileDialog, "getExistingDirectory", return_value="D:/out")
        self.actions.export.return_value = Path("D:/out/layers")
        self.actions.inspect.return_value = "inspected"
        dialog.exec_.return_value = W.QDialog.Rejected
        self.tools.export()
        self.settle()
        self.actions.export.assert_not_called()
        dialog.exec_.return_value = W.QDialog.Accepted
        dialog.mode.currentData.return_value = "full"
        dialog.clip.isChecked.return_value = True
        self.tools.export()
        self.settle()
        self.assertEqual(self.actions.export.call_args.args[2:6], ("inspected", "D:/out", "full", True))
        self.assertEqual(self.status(), "相对 TIFF 图层已导出。")
        self.assertEqual(self.tools._show_stitch_export(Path("x")), "透明层与合成图已导出。")
        self.assertEqual(folder.call_count, 1)

    def test_star_dialog_result_is_applied_when_adopted(self):
        dialog = self.patched(relative_tools, "StarPairsDialog").return_value
        self.backend.images.return_value = "images"
        dialog.exec_.return_value = W.QDialog.Accepted
        dialog.adopt.isEnabled.return_value = True
        self.patched(stitch_meteor, "geometry", return_value=("chart", None, []))
        self.actions.needs_seed.return_value = False
        self.tools.edit_stars("a")
        self.settle()
        self.actions.manual_result.assert_called_once()
        self.assertEqual(self.status(), "已采用人工星点定位，请保存工程。")
        dialog.exec_.return_value = W.QDialog.Rejected
        self.tools.edit_stars("a")
        self.settle()
        self.assertEqual(self.actions.manual_result.call_count, 1)
        self.actions.source_for.side_effect = KeyError("a")
        self.tools.edit_stars("a")
        self.assertEqual(self.errors(), ["'a'"])

    def test_star_dialog_seeds_an_external_panorama_that_has_no_chart(self):
        dialog = self.patched(relative_tools, "StarPairsDialog")
        dialog.return_value.exec_.return_value = W.QDialog.Accepted
        dialog.return_value.adopt.isEnabled.return_value = True
        dialog.return_value.binding, dialog.return_value.points = "binding", [[[1, 2]], [[3, 4]]]
        self.backend.images.return_value = "images"
        self.actions.needs_seed.return_value = True
        self.actions.seed_result.return_value = ("project", "deps")
        self.tools.edit_stars("a")
        self.settle()
        self.assertTrue(dialog.call_args.kwargs["seed"])
        self.actions.manual_result.assert_not_called()
        self.assertEqual(self.actions.seed_result.call_args.args[2:5], ("a", "binding", [[[1, 2]], [[3, 4]]]))
        self.actions.apply.assert_called_once_with(self.session, self.captured, "project", "deps")
        self.assertEqual(self.status(), "已建立外部全景投影，请重新检查照片并保存工程。")

    def test_formal_pair_export(self):
        folder = self.patched(W.QFileDialog, "getExistingDirectory", return_value="")
        plan = self.patched(formal_meteor_export, "plan_export")
        export = self.patched(formal_meteor_export, "export_pair", return_value="两张图")
        dialog = self.patched(stitch_export_dialog, "StitchExportDialog").return_value
        self.tools._formal_pair()
        plan.assert_not_called()
        folder.return_value = "D:/out"
        dialog.exec_.return_value = W.QDialog.Rejected
        self.tools._formal_pair()
        self.assertIsNone(self.tools.worker)
        dialog.exec_.return_value = W.QDialog.Accepted
        self.tools._formal_pair()
        self.settle()
        export.assert_called_once()
        self.assertEqual(self.status(), "正式流星双图已导出至 两张图")


class DialogActionTests(Base):
    def test_restore_needs_confirmation_and_respects_cancel(self):
        question = self.patched(W.QMessageBox, "question", return_value=W.QMessageBox.Cancel)
        self.tools.restore("a")
        self.actions.restore_automatic.assert_not_called()
        question.return_value = W.QMessageBox.Yes
        self.tools.restore("a")
        self.actions.restore_automatic.assert_called_once_with(self.session, self.captured, "a")
        self.assertIn("已恢复自动匹配", self.status())

        def stop(*args):
            self.tools.cancel()
            return W.QMessageBox.Yes
        question.side_effect = stop
        self.tools.restore("a")
        self.assertEqual(self.actions.restore_automatic.call_count, 1)
        self.assertEqual(self.status(), "相对处理已停止。")
        self.assertFalse(self.controller.busy)

    def test_group_edit_and_move(self):
        dialog = self.patched(relative_tools, "GroupDialog").return_value
        dialog.exec_.return_value = W.QDialog.Accepted
        dialog.values.return_value = {"name": "n"}
        self.tools.edit_group("a")
        self.actions.group_edit.assert_called_once_with(self.session, self.captured, "g", {"name": "n"})
        self.tools.edit_group(None)
        self.assertIsNone(self.actions.group_edit.call_args.args[2])
        choose = self.patched(W.QInputDialog, "getItem", return_value=("2. 二", True))
        self.tools.move(["a"])
        self.actions.move.assert_called_once_with(self.session, self.captured, ["a"], "h")
        choose.return_value = ("1. 组", False)
        self.tools.move(["a"])
        self.assertEqual(self.actions.move.call_count, 1)


class StitchReviewTests(Base):
    def setUp(self):
        super().setUp()
        self.patched(stitch_meteor, "geometry", return_value=("chart", None, []))
        self.patched(stitch_meteor, "base_identity", return_value="identity")
        self.current = self.patched(stitch_meteor, "current_alignment", return_value=True)
        self.region = self.patched(stitch_meteor_layer, "region_preview", return_value="region")
        self.warm = self.patched(stitch_meteor_layer, "warm_region_preview")
        self.actions.reference_for.return_value = "ref"
        self.project["sources"][0].update(binding=[0, ["a.tif", 1, 1]], stitch_alignment={"candidates": []})
        self.dialog = self.patched(dialogs, "StitchReviewDialog")

    def test_callbacks_preview_and_commit_then_selects_the_target(self):
        page = self.window._meteors
        page.dialog.isVisible.return_value = True
        page.inspector.action.isVisible.return_value = False
        page.compact_action.rect.return_value = QtCore.QRect(0, 0, 4, 4)
        page.compact_action.mapToGlobal.return_value = QtCore.QPoint(0, 0)
        seen = {}

        def make(window, backend, reference, start, load, commit, state, preview, warm):
            cancelled = lambda: False
            seen["source"] = load("a")
            seen["preview"] = preview("a", [], "c", cancelled)
            warm(cancelled)
            self.current.return_value = False
            with self.assertRaisesRegex(ValueError, "定位依据已变化"):
                load("a")
            commit("a", [{"id": "c"}])
            dialog = MagicMock(target=("a", "c"), group_complete=True)
            dialog.exec_.return_value = W.QDialog.Accepted
            return dialog

        self.dialog.side_effect = make
        tip = self.patched(W.QToolTip, "showText")
        self.tools.review_stitch("a", "c")
        self.assertEqual(seen["preview"], "region")
        self.warm.assert_called_once()
        self.actions.apply.assert_called_once()
        page.select.assert_called_once_with("a", "c")
        page.dialog.reject.assert_called_once_with()
        tip.assert_called_once()
        self.assertEqual(self.errors(), [])

    def test_damaged_project_is_reported(self):
        del self.project["meteorcraft_ui"]["selected_reference"]
        self.tools.review_stitch("a")
        self.assertEqual(self.errors(), ["'selected_reference'"])


if __name__ == "__main__":
    unittest.main()
