"""Export, task, recovery and processing controllers against a mock window and session."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt5 import QtCore, QtGui, QtWidgets

from meteor_align import ha_adoption, meteor_viewport
from meteorcraft_ui import exports, meteors, processing, recovery, tasks, viewport_detail
from meteorcraft_ui.qt_runtime import prepare_qt
from tests.tempcache import cache_root


class Controller(QtCore.QObject):
    def __init__(self):
        super().__init__()
        self.session, self.window = MagicMock(), MagicMock()
        for name in ("processing", "tasks", "meteors", "exports", "stitching", "relative_tools"):
            setattr(self, name, MagicMock())
        self.tasks.running = False
        self.recovery = MagicMock(capturing=False)
        self.window._meteors.block_manual_draft.return_value = False
        self.busy = False
        self._refresh, self.choose_project_file, self._show_import_issues = MagicMock(), MagicMock(), MagicMock()


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        folder = TemporaryDirectory(dir=cache_root())
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name).resolve()
        self.controller = Controller()
        self.window, self.session = self.controller.window, self.controller.session
        self.session.path = self.folder / "a.mcproj"

    def patched(self, target, name, *args, **kwargs):
        patcher = patch.object(target, name, *args, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def wait(self, ready):
        deadline = time.monotonic() + 20
        while not ready():
            self.assertLess(time.monotonic(), deadline)
            self.app.processEvents()
            time.sleep(.005)

    def shown(self):
        return [c.args[0] for c in self.window.show_error.call_args_list if c.args[0]]


class ExportTests(Base):
    def setUp(self):
        super().setUp()
        self.session.export_status = {}
        self.export = exports.ExportController(self.controller)
        self.start = self.controller.processing.start

    def test_settings_and_directory_choice(self):
        with patch.object(self.export, "inspect") as inspect:
            self.export.settings({"background": "black"})
            inspect.assert_not_called()
            self.export.settings({"clipped_confirmation": True})
            inspect.assert_called_once_with()
        self.session.set_export_settings.side_effect = ValueError("无效设置")
        self.export.settings({})
        self.assertEqual(self.shown(), ["无效设置"])
        self.session.set_export_settings.side_effect = None
        dialog = self.patched(QtWidgets.QFileDialog, "getExistingDirectory", return_value="")
        self.export.choose_directory()
        dialog.return_value = "D:/out"
        self.export.choose_directory()
        self.session.set_export_settings.assert_called_with({"output_directory": "D:/out"})
        self.controller.busy = True
        self.export.settings({"a": 1})
        self.export.choose_directory()
        self.export.run()
        self.assertEqual(dialog.call_count, 2)
        self.start.assert_not_called()

    def test_open_directory_only_opens_the_delivered_folder(self):
        opened = self.patched(QtGui.QDesktopServices, "openUrl", return_value=True)
        self.export.open_directory(str(self.folder))  # nothing delivered yet
        self.session.export_status = {"delivery": {"directory": str(self.folder)}}
        self.export.open_directory(str(self.folder))
        self.assertEqual(opened.call_count, 1)
        other = self.folder / "other"
        other.mkdir()
        self.export.open_directory(str(other))
        self.export.open_directory(str(self.folder / "missing"))
        opened.return_value = False
        self.export.open_directory(str(self.folder))
        self.assertEqual(len(self.shown()), 3)
        self.assertIn("无法打开输出目录", self.shown()[-1])

    def test_navigation_and_failed_starts(self):
        self.export.inspect()
        self.export.navigate("ha")
        self.assertTrue(self.export.pending)
        self.export.navigate("meteors")
        self.assertFalse(self.export.pending)
        self.window._navigate.assert_called_once_with("meteors")
        self.export.preview("other")
        self.start.return_value = False
        self.export.inspect()
        self.export.flush()
        self.assertEqual(self.window.set_export_task_result.call_args.args[0]["kind"], "export_inspect")
        self.export.run()
        self.assertIn("导出未启动", self.window.set_export_task_result.call_args.args[0]["message"])
        self.export.flush()
        self.export.reset()
        self.assertFalse(self.export.pending)

    def test_bad_preview_pixels_are_reported(self):
        for pixels in (None, np.zeros((2, 2), np.uint8), np.zeros((2, 2, 3), np.uint16)):
            self.assertIsNone(self.export._show_pixels({"pixels": pixels}))
        self.assertEqual(len(self.shown()), 3)
        self.assertTrue(self.export._show_pixels({"pixels": np.zeros((2, 3, 3), np.uint8), "view": "base"}))
        image, info = self.window.set_export_preview.call_args.args
        self.assertEqual(((image.width(), image.height()), info), ((3, 2), {"view": "base"}))

    def test_detail_renderer_is_bound_for_stitched_bases(self):
        self.patched(ha_adoption, "reference_binding", return_value={})
        detail = self.patched(viewport_detail, "ViewportDetail")
        source = self.patched(meteor_viewport, "MeteorViewportSource")
        self.patched(meteor_viewport, "MeteorBaseTiles")
        page = self.window._export
        request = {"kind": "export_preview", "view": "base", "snapshot": {}, "stitch_group": True}
        self.export._bind_detail(dict(request, ha_only=True))
        self.assertIn("Hα", page.image.setToolTip.call_args.args[0])
        self.export._bind_detail(dict(request, stitch_group=False))
        self.assertIn("外部 TIFF", page.image.setToolTip.call_args.args[0])
        detail.assert_not_called()
        self.export._bind_detail(request)
        self.assertIs(detail.return_value.renderer_factory, source.return_value.renderer)
        context = detail.call_args.args[1]
        self.assertIs(context(), source.return_value.context)
        self.export._bind_detail(request)
        detail.assert_called_once()
        self.export._clear_detail()
        self.assertIsNone(self.export.detail_source)
        self.assertIsNone(detail.return_value.renderer_factory)
        source.side_effect = ValueError("缺少原片")
        self.export._bind_detail(request)
        page.set_detail_error.assert_called_once_with("缺少原片")


class TaskTests(Base):
    def setUp(self):
        super().setUp()
        self.store = self.patched(tasks, "TaskStore").return_value
        self.store.records.return_value = []
        self.store.get.return_value = {"id": "t", "kind": "solve", "state": "running"}
        self.store.begin.return_value = "t"
        self.tasks = tasks.TaskController(self.controller)
        self.tasks.bind()

    def test_rows_format_times_and_unknown_states(self):
        row = self.tasks._row({"kind": "solve", "state": "odd", "started_at": "bad"})
        self.assertEqual((row["name"], row["status"], row["time"], row["phase"]), ("自动定位", "需检查", "—", "—"))
        self.assertRegex(self.tasks._row({"started_at": time.time()})["time"], r"^\d\d:\d\d$")
        self.assertRegex(self.tasks._row({"started_at": "2001-02-03T04:05:06"})["time"], r"^\d\d-\d\d$")

    def test_store_failures_are_shown(self):
        self.patched(tasks, "TaskStore", side_effect=OSError("坏了"))
        self.tasks.token = None
        self.tasks.bind()
        self.assertIsNone(self.tasks.store)
        with self.assertRaisesRegex(ValueError, "无法建立任务记录"):
            self.tasks.begin("solve")
        self.tasks.store = self.store
        self.store.records.side_effect = OSError("读")
        self.assertEqual(self.tasks._rows(), [])
        self.store.records.side_effect = None
        self.tasks.begin("solve")
        self.store.progress.side_effect = OSError("写")
        self.tasks.progress(1, 2, "步骤")
        self.store.finish.side_effect = OSError("存")
        self.tasks.finish({"state": "failed", "message": "x"})
        self.assertEqual(len(self.shown()), 4)
        self.assertIsNone(self.tasks.current)
        self.tasks.progress(1, 2, "忽略")

    def test_resume_only_checked_rows(self):
        self.tasks.resume("t")
        self.assertIn("尚未通过恢复检查", self.shown()[-1])
        self.tasks.rows = [{"id": "t", "can_resume": True}]
        self.tasks.resume("t")
        self.controller.processing.start.assert_called_once_with("solve", resume_record=self.store.get.return_value)
        self.store.get.side_effect = KeyError("t")
        self.tasks.resume("t")
        self.assertIn("无法恢复任务", self.shown()[-1])
        self.controller.busy = True
        self.tasks.resume("t")
        self.assertEqual(self.controller.processing.start.call_count, 1)

    def test_output_folder_and_reason(self):
        opened = self.patched(QtGui.QDesktopServices, "openUrl", return_value=True)
        self.tasks.open_directory("t")
        self.assertIn("任务目录", self.shown()[-1])
        self.store.get.return_value = {"output": str(self.folder)}
        self.tasks.open_directory("t")
        opened.assert_called_once()
        information = self.patched(QtWidgets.QMessageBox, "information")
        self.tasks.rows = [{"id": "t", "message": "失败原因", "recovery_reason": "建议"}]
        self.tasks.show_reason("t")
        self.tasks.show_reason("none")
        information.assert_called_once()
        self.assertEqual(information.call_args.args[2], "失败原因\n\n建议")

    def rows(self, *rows):
        self.store.records.return_value = [dict(row) for row in rows]

    def test_inspection_marks_resumable_rows(self):
        self.rows({"id": "1", "kind": "export_run", "state": "cancelled", "output": "a"},
                  {"id": "2", "kind": "export_run", "state": "failed", "output": "done"},
                  {"id": "3", "kind": "classify", "state": "failed"},
                  {"id": "4", "kind": "import", "state": "failed"},
                  {"id": "5", "kind": "classify", "state": "completed", "resumed_from": "3"},
                  {"id": "6", "kind": "export_run", "state": "completed", "output": "done"})
        self.session.create_processing_request.return_value = {}
        check = self.patched(tasks, "inspect_recovery", return_value={"can_resume": True, "restart": True})
        self.tasks.inspect()
        self.wait(lambda: not self.tasks.running)
        rows = {row["id"]: row for row in self.tasks.rows}
        self.assertEqual(rows["1"]["status"], "已停止·可重启")
        self.assertEqual([rows[i]["status"] for i in "23"], ["已恢复", "已恢复"])
        self.assertEqual(rows["4"]["recovery_reason"], "此任务没有恢复记录。")
        check.assert_called_once()

    def test_unreadable_export_inputs_and_requests_block_resuming(self):
        self.rows({"id": "1", "kind": "export_run", "state": "cancelled", "output": "a"})
        self.session.create_processing_request.return_value = {}
        self.session._backend.export.recovery_inputs.side_effect = OSError("缺少输入")
        self.tasks.inspect()
        self.wait(lambda: not self.tasks.running)
        self.assertEqual((self.tasks.rows[0]["status"], self.tasks.rows[0]["recovery_reason"]),
                         ("需重新计算", "缺少输入"))
        self.session.create_processing_request.side_effect = ValueError("无底图")
        self.tasks.inspect()
        self.wait(lambda: not self.tasks.running)
        self.assertEqual(self.tasks.rows[0]["recovery_reason"], "无底图")

    def test_inputs_changed_during_inspection_and_worker_errors(self):
        self.rows({"id": "1", "kind": "export_run", "state": "failed"})
        self.session.create_processing_request.side_effect = [{"v": 1}, {"v": 2}]
        check = self.patched(tasks, "inspect_recovery", return_value={"can_resume": True})
        self.tasks.inspect()
        self.wait(lambda: not self.tasks.running)
        self.assertEqual((self.tasks.rows[0]["can_resume"], self.tasks.rows[0]["status"]), (False, "需重新计算"))
        self.session.create_processing_request.side_effect = None
        self.session.create_processing_request.return_value = {}
        check.side_effect = OSError("检查坏了")
        self.tasks.inspect()
        self.wait(lambda: not self.tasks.running)
        self.assertIn("检查恢复资料失败", self.shown()[-1])
        self.controller.busy = True
        self.tasks.inspect()
        self.assertIsNone(self.tasks.worker)


class RecoveryTests(Base):
    def setUp(self):
        super().setUp()
        self.store = MagicMock()
        self.recovery = recovery.RecoveryController(self.controller, self.store)
        self.recovery._timer.stop()
        self.session.recovery_revision = None

    def settle(self):
        self.wait(lambda: not self.recovery.running)

    def test_available_path_skips_existing(self):
        source = self.folder / "p.mcproj"
        (self.folder / "p-恢复.mcproj").write_bytes(b"")
        self.assertEqual(recovery._available_recovery_path(source).name, "p-恢复2.mcproj")

    def test_tick_records_each_revision_once_and_remembers_failures(self):
        self.patched(QtWidgets.QApplication, "activeModalWidget", return_value=None)
        self.session.recovery_revision = 1
        self.recovery._tick()
        self.settle()
        self.recovery._tick()
        self.assertEqual(self.store.write.call_count, 1)
        self.store.write.side_effect = OSError("磁盘已满")
        self.session.recovery_revision = 2
        self.recovery._tick()
        self.settle()
        self.recovery._tick()
        self.assertEqual(self.store.write.call_count, 2)
        self.assertIn("自动快照未保存", self.shown()[-1])
        self.controller.stitching.flush_mode.assert_called()

    def test_snapshot_waits_for_a_pause_but_not_forever(self):
        settled = self.recovery._settled
        self.session.recovery_revision = 1
        self.assertFalse(settled(0))
        self.assertFalse(settled(9))
        self.assertTrue(settled(10))
        for second in range(0, 120, 5):  # a change every five seconds
            self.session.recovery_revision += 1
            self.assertFalse(settled(second), second)
        self.session.recovery_revision += 1
        self.assertTrue(settled(120))
        self.recovery._recorded_revision = self.session.recovery_revision
        self.assertFalse(settled(500))
        self.session.recovery_revision += 1
        self.assertFalse(settled(501))

    def test_retirements_are_queued_while_busy(self):
        done = []
        self.recovery.retire(None, lambda: done.append(1))
        self.assertEqual(done, [1])
        self.controller.busy = True
        self.recovery.retire("token")
        self.recovery.retire("token2", lambda: done.append(2))
        self.assertIn("当前有任务运行", self.shown()[-1])
        self.controller.busy = False
        self.patched(QtWidgets.QApplication, "activeModalWidget", return_value=None)
        self.store.retire.side_effect = OSError("只读")
        self.recovery._tick()
        self.settle()
        self.store.retire.assert_called_once_with("token")
        self.assertIn("无法标记", self.shown()[-1])
        self.recovery.retire("t3", lambda: done.append(3))
        self.settle()
        self.assertEqual(done, [1])
        self.store.retire.side_effect = None
        self.recovery.retire("t4", lambda: done.append(4))
        self.settle()
        self.assertEqual(done, [1, 4])

    def test_availability_waits_for_tasks(self):
        self.controller.tasks.running = True
        self.recovery.refresh_availability()
        self.assertTrue(self.recovery._availability_timer.isActive())
        self.controller.tasks.running = False
        self.window.tasks_visible = True
        self.store.list_snapshots.return_value = [{}]
        self.recovery._refresh_tasks_page()
        self.settle()
        self.window.set_recovery_available.assert_called_once_with(True)

    def test_open_falls_back_to_the_file_dialog(self):
        for rows in (OSError("坏"), []):
            self.store.list_snapshots.side_effect = rows if isinstance(rows, OSError) else None
            self.store.list_snapshots.return_value = rows
            self.recovery.choose_open()
            self.settle()
        self.assertEqual(self.controller.choose_project_file.call_count, 2)
        self.assertIn("无法读取恢复快照", self.shown()[-1])

    def test_dialog_choices(self):
        dialog = self.patched(recovery, "RecoveryDialog")
        dialog.OPEN_FILE = 2
        self.store.list_snapshots.return_value = [{}]
        self.window.tasks_visible = False
        self.recovery.choose_snapshot()
        self.settle()
        dialog.assert_not_called()
        self.window.tasks_visible = True
        dialog.return_value.exec_.return_value = 2
        self.recovery.choose_snapshot()
        self.settle()
        self.controller.choose_project_file.assert_called_once_with()
        dialog.return_value.exec_.return_value = QtWidgets.QDialog.Accepted
        dialog.return_value.selection = {"can_restore": True}
        with patch.object(self.recovery, "_choose_destination") as choose:
            self.recovery.choose_snapshot()
            self.settle()
        choose.assert_called_once_with({"can_restore": True})

    def test_destination_must_be_new(self):
        taken = self.folder / "taken.mcproj"
        taken.write_bytes(b"")
        record = {"id": "s", "source_path": str(self.folder / "p.mcproj")}
        choose = self.patched(QtWidgets.QFileDialog, "getSaveFileName",
                              side_effect=[(str(taken), ""), (str(self.folder / "new.mcproj"), ""), ("", "")])
        warn = self.patched(QtWidgets.QMessageBox, "warning")
        with patch.object(self.recovery, "restore") as restore:
            self.recovery._choose_destination(record)
            self.recovery._choose_destination(record)
        warn.assert_called_once()
        restore.assert_called_once_with("s", self.folder / "new.mcproj")
        self.assertEqual(choose.call_count, 3)

    def test_restore_publishes_then_refreshes(self):
        self.controller._may_leave = MagicMock(return_value=False)
        self.controller._take_recovery_retirement = MagicMock(return_value=None)
        self.recovery.restore("s", self.folder / "n.mcproj")
        self.assertFalse(self.recovery.running)
        self.controller._may_leave.return_value = True
        self.recovery.restore("s", self.folder / "n.mcproj")
        self.settle()
        self.session.restore_recovery_snapshot.assert_called_once_with(
            self.store.get.return_value, self.folder / "n.mcproj")
        self.controller._refresh.assert_called_once_with()
        self.session.restore_recovery_snapshot.side_effect = ValueError("损坏")
        self.recovery.restore("s", self.folder / "n.mcproj")
        self.settle()
        self.assertIn("无法恢复项目", self.shown()[-1])


class ProcessingTests(Base):
    def setUp(self):
        super().setUp()
        self.processing = processing.ProcessingController(self.controller)
        self.processing.flow = MagicMock()
        self.processing.flow.completed.return_value = False
        self.request = {"kind": "solve", "purpose": "meteor", "token": self.session.material_token,
                        "snapshot": {"sources": [{"id": "a"}]}}
        self.session.create_processing_request.return_value = self.request
        self.session.apply_processing_result.side_effect = lambda request, result: result

    def finish(self, result):
        self.processing.request = self.request
        self.processing._complete(result)

    def test_refused_starts(self):
        self.controller.busy = True
        self.assertFalse(self.processing.start("solve"))
        self.controller.busy = False
        self.assertFalse(self.processing.start("classify", source_ids={"other"}))
        self.session.create_processing_request.side_effect = ValueError("没有素材")
        self.assertFalse(self.processing.start("solve"))
        self.assertEqual(self.shown(), ["没有素材"])

    def test_failed_items_are_listed_and_settings_continue_to_solve(self):
        self.finish({"kind": "solve", "state": "completed", "message": "结束",
                     "items": [{"id": "a", "state": "failed", "message": "星少"}]})
        issues = self.controller._show_import_issues.call_args.args[0]
        self.assertEqual(issues, [{"path": "a", "reason": "星少"}])
        self.request["kind"] = "settings"
        self.processing.flow.prompt_settings.return_value = {"f": 1}
        with patch.object(self.processing, "start") as start:
            self.finish({"kind": "settings", "state": "completed", "settings": {}})
        start.assert_called_once_with("solve", "meteor", {"f": 1})

    def test_publication_errors_and_cancellation(self):
        self.finish({"state": "blocked", "message": "缺少底图"})
        self.assertEqual(self.shown()[-1], "缺少底图")
        self.session.apply_processing_result.side_effect = ValueError("工程已变化")
        self.finish({"state": "completed"})
        self.assertEqual(self.shown()[-1], "工程已变化")
        self.assertFalse(self.controller.busy)
        self.session.apply_processing_result.side_effect = lambda request, result: result
        self.request["kind"] = "meteor_adopt"
        self.processing.stopping = True
        self.finish({"state": "completed", "recipe": 1})
        result = self.session.apply_processing_result.call_args.args[1]
        self.assertEqual((result["state"], "recipe" in result), ("cancelled", False))
        self.controller.meteors.completed.assert_called()

    def test_role_changes(self):
        self.processing.set_role("a", "sky")
        self.session.set_material_role.assert_called_once_with("a", "sky")
        self.session.set_material_role.side_effect = ValueError("拒绝")
        self.processing.set_role("a", "sky")
        self.assertEqual(self.shown(), ["拒绝"])
        self.controller.busy = True
        self.processing.set_role("a", "sky")
        self.assertEqual(self.session.set_material_role.call_count, 2)

    def worker(self, result=None, error=""):
        worker = MagicMock(result=result, error=error)
        self.processing.worker = worker
        self.processing.request = self.request
        with patch.object(self.processing, "sender", return_value=worker):
            self.processing._finished()

    def test_worker_outcomes(self):
        with patch.object(self.processing, "_complete") as complete:
            self.worker(error="崩溃")
            self.assertEqual(complete.call_args.args[0]["message"], "崩溃")
            self.worker()
            self.assertEqual(complete.call_args.args[0]["message"], "任务没有返回结果。")
            self.processing.stopping = True
            self.worker({"state": "launch", "staging_directory": "s"})
            self.assertEqual(complete.call_args.args[0]["state"], "cancelled")
            self.processing.stopping = False
            self.controller.tasks.launched.side_effect = OSError("写不了")
            self.worker({"state": "launch"})
            self.assertIn("无法保存任务启动记录", complete.call_args.args[0]["message"])

    def test_child_output_becomes_progress(self):
        process = MagicMock()
        process.readAllStandardOutput.return_value = (
            'METEOR_FRAME {"done": 2, "total": 5, "message": "帧"}\n@@FLOW not json\n\n普通输出\n尾'.encode())
        self.processing.process = process
        self.processing._decoder = __import__("codecs").getincrementaldecoder("utf-8")("replace")
        with patch.object(self.processing, "_progress") as progress:
            self.processing._read_output()
        self.assertEqual([c.args for c in progress.call_args_list],
                         [(2, 5, "帧"), (0, 0, "@@FLOW not json"), (0, 0, "普通输出")])
        self.assertEqual(self.processing._line_buffer, "尾")
        process.errorString.return_value = "启动失败"
        with patch.object(self.processing, "_process_finished") as finished:
            self.processing._process_failed(QtCore.QProcess.FailedToStart)
        finished.assert_called_once()
        self.assertEqual(self.processing._process_error, "启动失败")
        process.state.return_value = QtCore.QProcess.Running
        self.processing._kill()
        process.kill.assert_called_once_with()


class MeteorTests(Base):
    def setUp(self):
        super().setUp()
        self.meteors = meteors.MeteorController(self.controller)
        self.page = self.window._meteors
        self.page.manual_dialog.isVisible.return_value = False
        self.page.manual_image_record = {"source_id": "a", "source_size": [4, 3], "signature": "s"}

    def test_review_changes_refresh_and_report_failures(self):
        self.meteors.decide("a", "c", "rejected")
        self.meteors.decide_many("a", "rejected")
        self.meteors.parameters("a", {"feather_px": 1})
        self.meteors.manual_parameters("a", {"expansion_px": 1})
        self.meteors.undo_manual("a")
        self.assertEqual(self.controller._refresh.call_count, 5)
        self.session.set_meteor_candidate_decision.side_effect = ValueError("决定失败")
        self.session.undo_manual_selection.side_effect = ValueError("撤销失败")
        self.meteors.decide("a", "c", "rejected")
        self.meteors.undo_manual("a")
        self.assertEqual(self.shown(), ["决定失败", "撤销失败"])
        self.controller.busy = True
        for call in (lambda: self.meteors.decide("a", "c", "kept"), lambda: self.meteors.undo_manual("a"),
                     lambda: self.meteors.start("meteor_detect"), lambda: self.meteors.begin_manual("a", False),
                     lambda: self.meteors.apply_manual({}, [])):
            call()
        self.assertEqual(self.controller._refresh.call_count, 5)
        self.controller.processing.start.assert_not_called()

    def test_manual_edit_requires_the_photo_that_is_on_screen(self):
        self.session.create_manual_edit.return_value = {"source_id": "a", "source_size": (4, 3), "signature": "s"}
        self.meteors.begin_manual("a", True)
        self.page.start_manual_edit.assert_called_once()
        self.session.create_manual_edit.return_value = {"source_id": "a", "source_size": (4, 3), "signature": "new"}
        self.meteors.begin_manual("a", True)
        self.page.start_manual_edit.assert_called_once()
        self.page.retry_preview.assert_called_once_with()
        self.assertIn("原图已变化", self.shown()[-1])

    def test_manual_apply_reports_where_the_user_is_editing(self):
        self.meteors.apply_manual({}, [])
        self.page.manual_committed.assert_called_once_with(
            self.session.apply_manual_edit.return_value, appending=True, modifying=False)
        self.session.apply_manual_edit.side_effect = ValueError("保存失败")
        self.meteors.apply_manual({}, [])
        self.assertEqual(self.shown(), ["保存失败"])
        self.page.manual_dialog.isVisible.return_value = True
        self.meteors.apply_manual({}, [])
        self.page.manual_dialog.set_error.assert_called_once_with("保存失败")

    def test_a_task_or_preview_that_cannot_start_is_reported(self):
        self.page.generated_target = False
        self.controller.processing.start.return_value = False
        self.meteors.start("meteor_detect")
        self.meteors.preview("a", "", "source")
        self.meteors.flush()
        kinds = [c.args[0]["kind"] for c in self.window.set_meteor_task_result.call_args_list]
        self.assertEqual(kinds, ["meteor_detect", "meteor_preview"])

    def test_undecodable_preview_pixels_are_reported(self):
        for pixels in (None, np.zeros((2, 2), np.uint8), np.zeros((2, 2, 3), np.float32)):
            self.meteors._show_pixels(pixels, {"source_id": "a"})
        self.assertEqual(len(self.shown()), 3)
        self.window.set_meteor_preview.assert_not_called()
        self.meteors._show_pixels(np.zeros((2, 2, 4), np.uint8), {})
        self.assertEqual(self.window.set_meteor_preview.call_args.args[0].width(), 2)


if __name__ == "__main__":
    unittest.main()
