"""ProjectController: leaving guards, dialogs, material actions and refusals."""
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, PropertyMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore, QtWidgets

from meteorcraft_ui import app as app_module
from meteorcraft_ui.app import ProjectController
from meteorcraft_ui.application.session import ProjectError
from meteorcraft_ui.ui.item_hover import HoverMenu
import test_stitch_photo_list as photo

Box, Files = QtWidgets.QMessageBox, QtWidgets.QFileDialog


class ControllerTests(photo.StitchPhotoListTests):
    test_flags_persist_and_follow_the_selection = None  # only its setUp and helpers are reused

    def setUp(self):
        super().setUp()
        self.errors = []
        patch.object(self.window, "show_error", self.errors.append).start()
        self.addCleanup(patch.stopall)
        self.table = self.window._materials.table
        self.page_ = self.window._materials
        # Lazy thumbnail decodes would make the leave guards depend on timing.
        self.controller._thumbnail_timer.timeout.disconnect()
        self.controller.recovery.finished.disconnect()
        self.wait(lambda: self.controller._preview_thread is None)

    def ids(self):
        return [row["id"] for row in self.session.project["sources"]]

    def test_leaving_is_refused_while_work_is_pending(self):
        c = self.controller
        guards = [
            (patch.object(c, "_busy", True), "当前任务仍在运行"),
            (patch.object(type(c.tasks), "running", PropertyMock(return_value=True)), "恢复资料仍在检查"),
            (patch.object(c, "_preview_thread", object()), "照片预览仍在读取"),
            (patch.object(c.meteors, "pending", object()), "流星预览仍在读取"),
            (patch.object(type(c.exports), "pending", PropertyMock(return_value=True)), "输出检查或预览"),
        ]
        for guard, message in guards:
            with guard:
                self.assertFalse(c._may_leave())
                self.assertFalse(c.open_project("x.mcproj"))
            self.assertIn(message, self.errors[-1])
        with patch.object(self.window._meteors, "block_manual_draft", return_value=True):
            self.assertFalse(c._may_leave())
            self.assertFalse(c.save())
            c.choose_save_as()
            c.history_step()

    def test_unsaved_changes_choice(self):
        c = self.controller
        self.assertTrue(self.session.dirty)
        dialog = app_module.UnsavedChangesDialog
        with patch.object(dialog, "exec_", return_value=0):
            self.assertFalse(c._may_leave())
        with patch.object(dialog, "exec_", return_value=dialog.DISCARD):
            self.assertTrue(c._may_leave())
        self.assertIsNotNone(c._take_recovery_retirement())
        with patch.object(dialog, "exec_", return_value=dialog.SAVE):
            self.assertTrue(c._may_leave())
        self.assertFalse(self.session.dirty)

    def test_file_dialog_choices_reach_import_and_open(self):
        c = self.controller
        with patch.object(Files, "getOpenFileNames", return_value=(["a.tif"], "")), \
                patch.object(c, "import_materials") as imported:
            c.choose_materials("ha")
        imported.assert_called_once_with(["a.tif"], "ha")
        with patch.object(Files, "getOpenFileName", return_value=("p.mcproj", "")), \
                patch.object(c, "open_project") as opened:
            c.choose_project_file()
        opened.assert_called_once_with("p.mcproj")
        with patch.object(c.recovery, "choose_open") as choose:
            c.choose_project()
        choose.assert_called_once_with()
        self.assertFalse(c.import_materials([], "base"))
        self.assertFalse(c.import_materials(["a.tif"], "other"))
        with patch.object(c.tasks, "begin", side_effect=RuntimeError("忙")):
            self.assertFalse(c.import_materials(["a.tif"], "base"))
        self.assertEqual(self.errors[-2:], ["请选择素材用途。", "忙"])
        self.assertFalse(c.busy)

    def test_opening_a_damaged_project_reports_and_stays_idle(self):
        self.session.save()
        broken = self.folder / "broken.mcproj"
        broken.write_bytes(b"not a package")
        self.assertFalse(self.controller.open_project(broken))
        self.assertIn("无法打开项目", self.errors[-1])
        self.assertFalse(self.controller.busy)

    def test_failed_import_and_report(self):
        c = self.controller
        before = self.ids()
        self.controller.import_materials([str(self.folder / "missing.tif")], "base")
        self.wait(lambda: c._import_thread is None)
        self.assertEqual(self.ids(), before)
        self.assertIn("missing.tif", c._import_report.findChild(QtWidgets.QPlainTextEdit).toPlainText())
        c.show_last_import_report()
        self.assertIsNotNone(c._import_report)
        with patch.object(self.session, "apply_material_import", side_effect=OSError("坏")):
            c.import_materials([str(self.folder / "east.tif")], "base")
            self.wait(lambda: c._import_thread is None)
        self.assertIn("导入失败", self.errors[-1])

    def test_cancelled_import_adds_nothing(self):
        c = self.controller
        before = self.ids()
        c.import_materials([str(self.folder / "east.tif")], "meteor")
        c.cancel_import()
        c._import_progress(1, 2, "x")
        self.wait(lambda: c._import_thread is None)
        self.assertEqual(self.ids(), before)
        self.assertNotIn("meteor", [row["usage"] for row in self.session.project["sources"]])

    def test_legacy_import_report_is_translated(self):
        c = self.controller
        legacy = {"import_report": {"imported": 2, "skipped": [{"name": "bad.tif", "reason": "损坏"}, 3]}}
        with patch.object(type(self.session), "project", PropertyMock(return_value=legacy)), \
                patch.object(c, "_show_import_issues") as show:
            c.show_last_import_report()
        self.assertEqual(show.call_args.args[0], [{"path": "bad.tif", "reason": "损坏"}])
        self.assertIn("新增 2 张", show.call_args.kwargs["caption_text"])

    def test_usage_and_enabled_changes_and_their_errors(self):
        c = self.controller
        first = self.ids()[0]
        c.set_material_usage(first, "ha")
        self.assertEqual(self.session.project["sources"][0]["usage"], "ha")
        c.set_material_enabled(first, "ha", False)
        self.assertFalse(self.session.project["sources"][0]["ha_enabled"])
        c.set_material_usage("nope", "ha")
        c.set_material_enabled("nope", "ha", True)
        self.assertEqual(len(self.errors), 2)
        with patch.object(c, "_busy", True), patch.object(self.session, "set_material_usage") as setter:
            c.set_material_usage(first, "base")
            c.set_material_enabled(first, "base", True)
            c.remove_material_selection()
        setter.assert_not_called()

    def test_removal_needs_confirmation(self):
        c = self.controller
        selected = self.ids()[:2]
        self.page_._purpose = "base"
        with patch.object(self.page_, "selected_material_ids", return_value=selected):
            with patch.object(Box, "question", return_value=Box.No):
                c.remove_material_selection()
            self.assertEqual(len(self.ids()), 3)
            with patch.object(Box, "question", return_value=Box.Yes) as ask:
                c.remove_material_selection()
        self.assertIn("2 张", ask.call_args.args[2])
        self.assertEqual(len(self.ids()), 1)
        with patch.object(self.page_, "selected_material_ids", return_value=self.ids() * 11), \
                patch.object(self.page_.model, "rows", [SimpleNamespace(source_id=self.ids()[0], name="x")]), \
                patch.object(Box, "question", return_value=Box.Yes) as ask, \
                patch.object(self.session, "remove_from_material_purpose", side_effect=ProjectError("拒绝")):
            c.remove_material_selection()
        self.assertIn("共 11 张", ask.call_args.args[2])
        self.assertEqual(self.errors[-1], "拒绝")

    def test_relinking_a_moved_original(self):
        c = self.controller
        first = self.ids()[0]
        old = Path(self.session.project["sources"][0]["path"])
        moved = old.with_name("moved.tif")
        old.rename(moved)
        with patch.object(self.page_, "selected_material_ids", return_value=[first]):
            with patch.object(Files, "getOpenFileName", return_value=("", "")):
                c.relink_material_selection()
            with patch.object(Files, "getOpenFileName", return_value=(str(moved), "")):
                with patch.object(Box, "question", return_value=Box.No):
                    c.relink_material_selection()
                self.assertNotIn("moved", self.session.project["sources"][0]["path"])
                with patch.object(Box, "question", return_value=Box.Yes):
                    c.relink_material_selection()
                    self.assertTrue(self.session.project["sources"][0]["path"].endswith("moved.tif"))
                    with patch.object(self.session, "relink_material", side_effect=ProjectError("尺寸不同")):
                        c.relink_material_selection()
        self.assertEqual(self.errors[-1], "尺寸不同")

    def test_save_as_dialog(self):
        c = self.controller
        with patch.object(c, "_preview_thread", object()):
            c.choose_save_as()
        self.assertIn("暂不能另存", self.errors[-1])
        with patch.object(Files, "getSaveFileName", return_value=("", "")):
            c.choose_save_as()
        source = self.session.path
        target = self.folder / "copy.mcproj"
        with patch.object(Files, "getSaveFileName", return_value=(str(target), "")):
            c.choose_save_as()
        self.wait(lambda: not c.recovery.running)
        self.assertEqual(self.session.path, target.resolve())
        self.assertNotEqual(source, self.session.path)
        with patch.object(Files, "getSaveFileName", return_value=(str(self.folder / "no" / "x.mcproj"), "")), \
                patch.object(self.session, "save_as", side_effect=ProjectError("拒绝访问")):
            c.choose_save_as()
            self.wait(lambda: not c.recovery.running)
        self.assertIn("无法另存项目", self.errors[-1])

    def test_first_save_of_an_untitled_project_asks_for_a_name(self):
        c = self.controller
        c._first_save = self.session.path
        with patch.object(Files, "getSaveFileName", return_value=("", "")):
            self.assertFalse(c.save())
        with patch.object(Files, "getSaveFileName", return_value=(str(self.session.path), "")):
            self.assertTrue(c.save())
        self.assertIsNone(c._first_save)
        c._first_save = self.session.path
        target = self.folder / "named.mcproj"
        with patch.object(Files, "getSaveFileName", return_value=(str(target), "")):
            self.assertTrue(c.save())
        self.assertEqual(self.session.path, target.resolve())
        self.wait(lambda: not c.busy and not c.recovery.running)
        with patch.object(c, "_busy", True):
            self.assertFalse(c.save())
        with patch.object(self.session, "save", side_effect=ProjectError("磁盘已满")):
            self.assertFalse(c.save())
        self.assertIn("保存失败", self.errors[-1])

    def test_new_project_dialog_creates_or_shows_the_error(self):
        c = self.controller
        self.session.save()
        seen = []

        def use(dialog):
            with patch.object(self.session, "create", side_effect=ProjectError("目录只读")), \
                    patch.object(dialog, "set_error", seen.append):
                dialog.create_requested.emit("a", str(self.folder))
            dialog.create_requested.emit("second", str(self.folder))

        with patch.object(app_module.NewProjectDialog, "exec_", use):
            c.new_project()
        self.assertEqual(seen, ["目录只读"])
        self.assertEqual(self.session.name, "second")

    def test_history_pages_and_home(self):
        c = self.controller
        self.session.save()
        first = self.ids()[0]
        c.set_material_enabled(first, "base", False)
        c.history_step()
        self.assertTrue(self.session.project["sources"][0].get("base_enabled", True))
        c.history_step(redo=True)
        self.assertFalse(self.session.project["sources"][0]["base_enabled"])
        with patch.object(self.session, "history_step", side_effect=ProjectError("无历史")):
            c.history_step()
        self.assertEqual(self.errors[-1], "无历史")
        with patch.object(self.session, "set_last_page", side_effect=ProjectError("只读")):
            c.page_changed("panorama")
        self.assertEqual(self.errors[-1], "只读")
        c.page_changed("panorama")
        self.assertEqual(self.session.last_page, "panorama")
        self.session.save()
        self.wait(lambda: c._preview_thread is None and c._preview_request is None)
        c.return_home()
        self.wait(lambda: self.session.path is None)
        c.page_changed("panorama")
        c._refresh()
        self.assertFalse(c.save())

    def test_ha_adoption_and_state(self):
        c = self.controller
        with patch.object(self.session, "set_ha_adoption", side_effect=ValueError("无效")):
            c._apply_ha({"x": 1})
        self.assertEqual(self.errors[-1], "无效")
        ha = self.window._ha
        with patch.object(self.session, "set_ha_adoption"), patch.object(c, "_refresh"), \
                patch.object(ha, "confirm_base_adoption") as removed, \
                patch.object(self.window._meteors, "confirm_base_adoption") as confirmed, \
                patch.object(self.window, "_navigate"), \
                patch.object(type(self.window), "current_page", PropertyMock(return_value="meteors")):
            ha._adoption = None
            c._apply_ha({"x": 1})
            confirmed.assert_called_once_with()
            ha._adoption = {"x": 1}
            c._apply_ha(None)
            removed.assert_called_once_with()

    def test_context_menus(self):
        c = self.controller
        shown = []
        with patch.object(HoverMenu, "exec_", lambda menu, *a: shown.append([x.text() for x in menu.actions()])):
            c._material_menu(QtCore.QPoint(-5, -5))
            index = self.page_.model.index(0, 0)
            with patch.object(self.table, "indexAt", return_value=index), \
                    patch.object(self.page_, "selected_material_ids", return_value=self.ids()[:1]):
                c._material_menu(QtCore.QPoint(1, 1))
                Path(self.session.project["sources"][0]["path"]).unlink()
                c._material_menu(QtCore.QPoint(1, 1))
            with patch.object(c, "_busy", True):
                c._material_menu(QtCore.QPoint(1, 1))
        self.assertEqual([len(actions) for actions in shown], [1, 1, 2])
        self.assertIn("查看上次导入报告…", shown[0])

    def test_thumbnail_and_preview_requests(self):
        c = self.controller
        c.request_material_preview("unknown")
        self.assertIsNone(c._preview_request)
        with patch.object(self.page_, "next_visible_thumbnail", return_value=None):
            c._start_visible_thumbnail()
        c._start_material_preview()
        self.assertIsNone(c._preview_thread)
        first, second = self.ids()[:2]
        c.request_material_preview(first)
        c.request_material_preview(second)  # replaces the pending request while one decodes
        self.wait(lambda: c._preview_thread is None and c._preview_request is None)


class RunTests(unittest.TestCase):
    def test_run_opens_the_requested_project_and_closes_the_session_on_quit(self):
        application = Mock()
        application.exec_.return_value = 5
        controller, window, session = Mock(), Mock(), Mock()
        with patch.object(app_module, "create_application", return_value=application), \
                patch.object(app_module, "apply_theme"), patch.object(app_module, "saved_theme"), \
                patch.object(app_module, "MainWindow", return_value=window), \
                patch.object(app_module, "ProjectController", return_value=controller), \
                patch("meteor_align.formal_workspace.recover_workspaces"), \
                patch.object(QtCore.QTimer, "singleShot", lambda _, call: call()):
            self.assertEqual(app_module.run(session, Path("a.mcproj")), 5)
        controller.open_project.assert_called_once_with(Path("a.mcproj"))
        application.aboutToQuit.connect.assert_called_once_with(session.close)
        window.show.assert_called_once_with()


if __name__ == "__main__":
    unittest.main()
