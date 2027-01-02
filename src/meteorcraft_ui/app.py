"""Project lifecycle controller. Widgets never write project files."""
from __future__ import annotations

from meteor_align.i18n import tr
from meteor_align import raw_input, raw_workspace
from datetime import datetime
import os
from pathlib import Path
import sys

from PyQt5 import QtCore, QtGui, QtWidgets

from .application.ha import adopted_record, shared_state
from .application.session import ProjectError, ProjectSession
from .application.material_tasks import MaterialPreviewThread, MaterialScanThread
from .application.raw_restore import developed
from .ui.dialogs import NewProjectDialog, UnsavedChangesDialog
from .ui.item_hover import HoverMenu
from .ui.motion import highlight
from .ui.theme import apply_theme
from .ui.appearance import saved_theme
from .ui.last_folder import PROJECT, SOURCE, remember, start_folder
from .ui.frames_prompt import MeteorFramesDialog
from . import raw_restore
from .ui import network_paths, working_folder
from .ui.materials import photo_filters, prefer_tiff
from .ui.window import MainWindow, _collect_dropped_tiffs
from .ui.working_folder import offer_working_folder
from .ui.language import create_application
from .processing import ProcessingController
from .meteors import MeteorController
from .exports import ExportController
from .stitching import StitchController
from .tasks import TaskController
from .settings import SettingsController
from .core_offer import CoreOffer
from .recovery import RecoveryController
from .reference_actions import install as install_reference_actions
from .reference_calibration import install as install_reference_calibration
from .relative_tools import install as install_relative_tools


class ProjectController(QtCore.QObject):
    def __init__(self, session: ProjectSession, window: MainWindow):
        super().__init__(window)
        self.session = session
        self.window = window
        self._first_save = None
        self._busy = False
        self._import_thread = None
        self._preview_thread = None
        self._preview_request = None
        self._shown_material_token = None
        self._import_report = None
        self._sequence = None  # files of a sequence being imported, to take its middle frame as base
        window.new_requested.connect(self.new_project)
        window.open_requested.connect(self.choose_project)
        window.save_requested.connect(self.save)
        window.save_as_requested.connect(self.choose_save_as)
        window.history_requested.connect(self.history_step)
        window.remove_materials_requested.connect(self.remove_material_selection)
        window.relink_material_requested.connect(self.relink_material_selection)
        window.photo_action_requested.connect(self.photo_action)
        window.sequence_requested.connect(self.choose_sequence)
        window.sequence_files_requested.connect(self.start_sequence)
        window.base_mode_requested.connect(self.start_base_meteors)
        window.home_requested.connect(self.return_home)
        window.page_requested.connect(self.page_changed)
        window._ha.adoption_requested.connect(self._apply_ha)
        window._ha.panorama_requested.connect(lambda: window._navigate("panorama"))
        window._ha.export_requested.connect(lambda: window._navigate("export"))
        window._ha.skip_requested.connect(lambda: window._navigate("meteors"))
        window._ha.output_requested.connect(lambda key: self.reference_actions.export_output(key))
        window._ha.import_requested.connect(lambda paths: self.import_materials(paths, "ha"))
        window._ha.state_changed.connect(self._save_ha_state)
        window.import_materials_requested.connect(self.choose_materials)
        window.import_material_files_requested.connect(self._import_dropped)
        window.cancel_import_requested.connect(self.cancel_import)
        window.material_enabled_requested.connect(self.set_material_enabled)
        window.material_usage_requested.connect(self.set_material_usage)
        window.material_preview_requested.connect(self.request_material_preview)
        self.processing = ProcessingController(self)
        window._ha.busy_changed.connect(self._ha_busy_changed)
        self.reference_actions = install_reference_actions(self)
        self._refresh_reference_calibration = install_reference_calibration(self)
        self.relative_tools = install_relative_tools(self)
        self.window._materials.manage_menu.addAction(tr("查看上次导入报告…"), self.show_last_import_report)
        empty = self.window._materials.empty
        empty.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        empty.customContextMenuRequested.connect(lambda point: self._import_report_menu(empty, point))
        empty.setToolTip(tr("右键查看上次导入报告。"))
        self.meteors = MeteorController(self)
        self.exports = ExportController(self)
        self.tasks = TaskController(self)
        self.stitching = StitchController(self)
        self.settings = SettingsController(self)
        self.recovery = RecoveryController(self)
        self.core_offer = CoreOffer(self)
        table = self.window._materials.table
        table.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        table.customContextMenuRequested.connect(self._material_menu)
        self._thumbnail_timer = QtCore.QTimer(self)
        self._thumbnail_timer.setSingleShot(True)
        self._thumbnail_timer.setInterval(85)
        self._thumbnail_timer.timeout.connect(self._start_visible_thumbnail)
        self.window._materials.visible_thumbnail_requested.connect(self._thumbnail_timer.start)
        self.recovery.finished.connect(self._thumbnail_timer.start)
        self._recovery_to_retire = None
        # Finish the first ignored closeEvent before asking to close again.
        # Re-entering QWidget.close() inside closeEvent is suppressed by Qt.
        window.close_requested.connect(self.request_close, QtCore.Qt.QueuedConnection)
        window.show_home()

    @property
    def busy(self) -> bool:
        return self._busy or self.window._ha.busy

    @busy.setter
    def busy(self, value: bool):
        self._busy = value
        self.window._ha.setEnabled(not value)
        self.window._ha.inspector.setEnabled(not value)
        self._refresh_history()

    def _refresh_history(self):
        self.window.set_history_state(self.session.can_undo and not self._busy,
                                      self.session.can_redo and not self._busy)

    def _ha_busy_changed(self, busy):
        if not busy:
            self.processing.flush_pending()

    def history_step(self, redo=False):
        if (self.busy or self.tasks.running or self.recovery.running or self.meteors.running
                or self.exports.pending or self.reference_actions.sky_masks.worker
                or self.window._meteors.block_manual_draft()):
            return
        try:
            if self.session.history_step(redo=redo):
                opposite = self.window.undo_button if redo else self.window.redo_button
                available = opposite.isEnabled()
                self._refresh()
                if not available and opposite.isEnabled():
                    highlight(opposite)
        except (ValueError, ProjectError) as error:
            self.window.show_error(str(error))

    def _apply_ha(self, effect):
        previous = self.window._ha._adoption
        try:
            self.session.set_ha_adoption(effect)
        except (ValueError, OSError, ProjectError) as error:
            self.window.show_error(str(error))
            return
        self._refresh()
        if effect:
            self.window._navigate("meteors")
            if previous != effect and self.window.current_page == "meteors":
                self.window._meteors.confirm_base_adoption()
        elif previous:
            self.window._ha.confirm_base_adoption()

    def _save_ha_state(self, state):
        if self.session.path:
            if self.session.set_ha_state(state):
                project = self.session.project
                self.window.set_materials(project)
                self.stitching.refresh(project)
            self.exports.refresh()
            self.window.set_save_state(self.session.dirty)
            self._refresh_history()

    def _refresh(self) -> None:
        if self.session.path is None:
            self.window.show_home()
            return
        project = self.session.project or {}
        if any(row.get("usage") != "meteor" for row in developed(project.get("sources", []))):
            QtCore.QTimer.singleShot(0, lambda: raw_restore.restore_shown(self))
        self.window.show_project(
            self.session.name, str(self.session.path), self.session.dirty,
            page=self.session.last_page,
            source_count=len(project.get("sources", [])),
        )
        if self._shown_material_token != self.session.material_token:
            self._close_import_report()
            self.window.reset_materials()
            self._preview_request = None
            self._shown_material_token = self.session.material_token
            self.meteors.reset()
            self.exports.reset()
        self.window.set_materials(project)
        metadata = project.get("meteorcraft_ui") or {}
        stitch = adopted_record(project)
        if stitch:
            stitch["_project_path"] = str(self.session.path)
            from meteor_align.target_sky import matches
            if matches(project):
                stitch["_sky_mask"] = metadata["target_sky_mask"]
        self.window._ha.set_context(self.session.path, shared_state(project), stitch, files_dir=self.session.files_dir)
        target = metadata.get("selected_reference")
        self.window._ha.set_adoption_context(target, metadata.get("ha_adoption"))
        self.stitching.refresh(project)
        self.meteors.refresh(project)
        self.exports.refresh()
        self.tasks.bind()
        self.reference_actions.refresh()
        self._refresh_reference_calibration()
        self._refresh_history()

    def _may_leave(self) -> bool:
        if self.window._meteors.block_manual_draft():
            return False
        if self.busy:
            self.window.show_error(tr("当前任务仍在运行，请等待结束后再离开工程。"))
            return False
        if self.tasks.running:
            self.window.show_error(tr("恢复资料仍在检查，请等待结束后再离开工程。"))
            return False
        if self._preview_thread is not None:
            self.window.show_error(tr("照片预览仍在读取，请等待结束后再离开工程。"))
            return False
        if self.meteors.running or self.meteors.pending is not None:
            self.window.show_error(tr("流星预览仍在读取，请等待结束后再离开工程。"))
            return False
        if self.exports.pending:
            self.window.show_error(tr("输出检查或预览仍在等待处理，请完成后再离开工程。"))
            return False
        self._recovery_to_retire = None
        if not self.session.dirty:
            return True
        choice = UnsavedChangesDialog(self.window).exec_()
        if choice == UnsavedChangesDialog.SAVE:
            return self.save()
        if choice == UnsavedChangesDialog.DISCARD:
            self._recovery_to_retire = self.session.recovery_retirement()
            return True
        return False

    def _take_recovery_retirement(self):
        token, self._recovery_to_retire = self._recovery_to_retire, None
        return token

    @QtCore.pyqtSlot(str)
    def choose_materials(self, purpose: str) -> None:
        if self.busy or self.session.path is None:
            return
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(
            self.window, {"base": tr("导入底图照片"), "ha": tr("导入 Hα 照片"), "meteor": tr("导入流星照片")}[purpose],
            start_folder(SOURCE, self.session.path.parent), photo_filters(),
        )
        if paths:
            remember(SOURCE, paths[0])
            self.import_materials(paths, purpose)

    @QtCore.pyqtSlot()
    def choose_sequence(self) -> None:
        if self.busy or self.session.path is None:
            return
        folder = QtWidgets.QFileDialog.getExistingDirectory(self.window, tr("选择序列文件夹"), str(self.session.path.parent))
        if not folder:
            return
        files = _collect_dropped_tiffs([Path(folder)])
        if files:
            self.start_sequence(files)
        else:
            self.window.show_error(tr("仅支持导入 TIFF、RAW 或 JPG 照片。"))

    @QtCore.pyqtSlot(list)
    def start_sequence(self, files) -> None:
        """Every frame is a meteor frame; the middle one also becomes the base."""
        kept, skipped = prefer_tiff([str(path) for path in files])
        ordered = sorted(kept, key=lambda path: (Path(path).name.lower(), path))
        if self.import_materials(ordered, "meteor", skipped=skipped):
            self._sequence = ordered

    @QtCore.pyqtSlot()
    def start_base_meteors(self) -> None:
        if self.busy or self.session.path is None:
            return
        self._set_workflow("base_meteors")
        self.window._navigate("panorama")

    def _set_workflow(self, mode: str) -> None:
        try:
            self.session.set_workflow(mode)
        except ProjectError as error:
            self.window.show_error(str(error))
            return
        self._refresh()

    def _adopt_sequence_base(self, ordered) -> None:
        known = {}
        for row in (self.session.project or {}).get("sources", []):
            for key in ("path", "original_path"):  # a chosen raw is in the project as its developed TIFF
                if row.get(key):
                    known[os.path.normcase(row[key])] = row["path"]
        chosen = (os.path.normcase(str(Path(path).resolve())) for path in ordered)
        frames = [known[path] for path in chosen if path in known]
        if not frames:
            return
        self._set_workflow("sequence")
        self.window._navigate("panorama")
        self.reference_actions.adopt_path(frames[len(frames) // 2])

    @QtCore.pyqtSlot(list, str)
    def _import_dropped(self, paths, purpose: str) -> None:
        kept, skipped = prefer_tiff(paths)
        self.import_materials(kept, purpose, skipped=skipped)

    def import_materials(self, paths, purpose: str, *, skipped=(), then=None) -> bool:
        """Scan `paths` in the background, developing any raws first.

        `then(items)` takes the scanned photos instead of adding them to the project.
        """
        if self.busy or self.session.path is None or not paths:
            return False
        if purpose not in ("base", "ha", "meteor"):
            self.window.show_error(tr("请选择素材用途。"))
            return False
        folder = None
        if any(map(raw_input.needs_tiff, paths)):
            token = self.session.material_token
            folder = working_folder.ensure_working_folder(self.window)
            if folder is None or self.busy or self.session.material_token is not token:
                return False
        try:
            self.tasks.begin("import")
        except Exception as error:
            self.window.show_error(str(error))
            return False
        self.busy = True
        worker = MaterialScanThread(
            self.session, paths, purpose, self.session.material_token, self, folder=folder, skipped=skipped,
        )
        self._import_thread = worker
        self._import_then = then
        worker.space_requested.connect(self._confirm_raw_space)
        worker.progress.connect(self._import_progress)
        worker.finished.connect(self._import_finished)
        self.window.set_import_state(
            True, 0, len(worker.paths), tr("正在读取原照片") if folder else tr("正在检查 TIFF 素材…"))
        self.window.show_error("")
        worker.start()
        return True

    @QtCore.pyqtSlot(object, object)
    def _confirm_raw_space(self, count, required) -> None:
        worker = self.sender()
        confirmed = False
        try:
            if working_folder.confirm_space(self.window, count, required, worker.folder):
                folder = raw_workspace.working_folder()  # the dialog can change it
                if folder is not None:
                    worker.folder, confirmed = folder, True
        except (OSError, ValueError) as error:
            self.window.show_error(str(error))
        finally:
            if not confirmed:
                worker.cancelled.set()
            worker.space_answered.set()

    @QtCore.pyqtSlot(int, int, str)
    def _import_progress(self, done: int, total: int, message: str) -> None:
        worker = self._import_thread
        if worker is not None:
            stopping = worker.cancelled.is_set()
            self.tasks.progress(done, total, message, stopping)
            self.window.set_import_state(
                True, done, total, tr("正在停止，本批次不会加入工程…") if stopping else message,
                stopping=stopping,
            )

    @QtCore.pyqtSlot()
    def cancel_import(self) -> None:
        if self._import_thread is not None:
            self._import_thread.cancelled.set()
            self.tasks.progress(0, 0, tr("正在停止，本批次不会加入工程…"), True)
            self.window.set_import_state(
                True, message=tr("正在停止，本批次不会加入工程…"), stopping=True,
            )

    @QtCore.pyqtSlot()
    def _import_finished(self) -> None:
        worker = self._import_thread
        if worker is None or self.sender() is not worker:
            return
        # finished can precede OS thread-local cleanup; wait only after finished.
        worker.wait()
        self._import_thread = None
        self.busy = False
        sequence, self._sequence = self._sequence, None
        then, self._import_then = self._import_then, None
        message = tr("导入已取消，本批次未加入工程。")
        issues = []
        applied = False
        affected_ids = []
        state = "cancelled"
        try:
            if worker.cancelled.is_set():
                pass
            elif worker.error:
                raise ProjectError(worker.error)
            elif then is not None:
                if worker.token is self.session.material_token:
                    issues = worker.result["issues"]
                    state = "completed" if worker.result["items"] else "failed"
                    message = tr("原照片已转换。") if state == "completed" else tr("原照片无法使用，工程未改动。")
            else:
                report = self.session.apply_material_import(
                    worker.result, worker.purpose, worker.token,
                )
                applied = True
                state = "completed" if not report.get("cancelled") else "cancelled"
                issues = report.get("issues", [])
                if not report.get("cancelled"):
                    affected_ids = report["affected_ids"]
                    message = (
                        tr("新增 {v0} 张 · 共用 {v1} 张 · 重复 {v2} 张 · 未导入 {v3} 项", v0=report['added'], v1=report['shared'], v2=report['duplicates'], v3=len(issues))
                    )
            self._refresh()
        except Exception as error:
            state = "failed"
            message = tr("导入检查已结束，但界面更新失败。") if applied else tr("导入失败，本批次未加入工程。")
            self.window.show_error(f"{message}\n{error}")
        finally:
            self.tasks.finish({"state": state, "message": message})
            self.window.set_import_state(False, message=message)
            worker.deleteLater()
        if state == "completed" and affected_ids:
            self.window._materials.import_completed(worker.purpose, affected_ids)
        if issues:
            self._show_import_issues(issues)
        if then is not None and state == "completed":
            QtCore.QTimer.singleShot(0, lambda: then(worker.result["items"]))
        if sequence and state == "completed":
            QtCore.QTimer.singleShot(0, lambda: self._adopt_sequence_base(sequence))
        elif (state == "completed" and affected_ids and worker.purpose == "meteor"
                and self.window.current_page != "meteors"):
            self.processing.flow.classify_import(worker.purpose, affected_ids)
        QtCore.QTimer.singleShot(0, self.meteors.flush)
        QtCore.QTimer.singleShot(0, self.exports.flush)

    def _show_import_issues(self, issues, title=tr("未导入的素材"), caption_text=tr("以下文件未加入工程；原文件保持不变。")) -> None:
        self._close_import_report()
        dialog = QtWidgets.QDialog(self.window)
        dialog.setWindowTitle(title)
        dialog.resize(640, 360)
        layout = QtWidgets.QVBoxLayout(dialog)
        caption = QtWidgets.QLabel(caption_text)
        caption.setWordWrap(True)
        layout.addWidget(caption)
        details = QtWidgets.QPlainTextEdit()
        details.setReadOnly(True)
        details.setPlainText("\n\n".join(
            f"{item.get('path', '')}\n{item.get('reason', '无法导入')}" for item in issues
        ))
        layout.addWidget(details)
        close = QtWidgets.QPushButton(tr("关闭"))
        close.clicked.connect(dialog.close)
        layout.addWidget(close, 0, QtCore.Qt.AlignRight)
        self._import_report = dialog
        dialog.show()

    def _close_import_report(self) -> None:
        if self._import_report is not None:
            self._import_report.close()
            self._import_report.deleteLater()
            self._import_report = None

    @QtCore.pyqtSlot(str, str, bool)
    def set_material_enabled(self, source_id: str, purpose: str, enabled: bool) -> None:
        self.set_materials_enabled([source_id], purpose, enabled)

    def set_materials_enabled(self, source_ids, purpose, enabled) -> None:
        if self.busy:
            return
        try:
            self.session.set_materials_enabled(source_ids, purpose, enabled)
            self._refresh()
        except ProjectError as error:
            self.window.show_error(str(error))

    def raw_behind(self, path):
        """The raw of a JPEG meteor frame, to develop as TIFF16; None, after saying why, when it is gone."""
        for row in (self.session.project or {}).get("sources", []):
            raw = row.get("original_path")
            if os.path.normcase(row["path"]) == os.path.normcase(str(path)) and raw and Path(raw).is_file():
                return raw
        self.window.show_error(tr("{name} 是 JPEG 流星帧，作为底图前需从原 RAW 生成 16 位 TIFF，但找不到原 RAW。工程未改动。",
                                  name=Path(path).name))
        return None

    @QtCore.pyqtSlot(str, str)
    def set_material_usage(self, source_id: str, usage: str) -> None:
        if self.busy:
            return
        source = next((row for row in (self.session.project or {}).get("sources", []) if row.get("id") == source_id), None)
        if source and usage != "meteor" and raw_input.is_jpeg_frame(source["path"]):
            self._develop_master(source, usage)
            return
        rows = [source] if source else []
        if usage != "meteor" and not raw_restore.ensure(self, rows):  # an emptied photo may only stay a meteor frame
            return
        try:
            self.session.set_material_usage(source_id, usage)
            self._refresh()
        except ProjectError as error:
            self.window.show_error(str(error))

    def _develop_master(self, source, usage) -> None:
        """A JPEG meteor frame changes use: bind it to the TIFF16 of its raw first, or change nothing."""
        raw = self.raw_behind(source["path"])
        if raw is None:
            return

        def bind(items):
            try:
                self.session.relink_material(source["id"], items[0]["path"], original_path=items[0]["original_path"])
                self.session.set_material_usage(source["id"], usage)
            except (OSError, ValueError, ProjectError) as error:
                self.window.show_error(str(error))
            self._refresh()

        self.import_materials([raw], "base", then=bind)

    @QtCore.pyqtSlot(str)
    def request_material_preview(self, source_id: str) -> None:
        project = self.session.project or {}
        source = next((item for item in project.get("sources", []) if item.get("id") == source_id), None)
        if source is None:
            self._preview_request = None
            return
        self._preview_request = (self.session.material_token, source_id, source.get("path", ""))
        # Only one full-image decode at a time; rapidly selected rows replace the pending request.
        if self._preview_thread is None:
            self._start_material_preview()

    def _start_visible_thumbnail(self):
        if self.busy or self._preview_thread is not None or self._preview_request is not None:
            return
        page = self.window._materials
        material = page.next_visible_thumbnail()
        if material is None:
            return
        token = self.session.material_token
        if token is None or token is not self._shown_material_token:
            return
        page.model.set_thumbnail_pending(material)
        self._start_material_preview((token, material.source_id, material.path))

    def _start_material_preview(self, request=None) -> None:
        request = request or self._preview_request
        if request is None:
            return
        worker = MaterialPreviewThread(self.session, request, self)
        self._preview_thread = worker
        worker.finished.connect(self._preview_finished)
        worker.start()

    @QtCore.pyqtSlot()
    def _preview_finished(self) -> None:
        worker = self._preview_thread
        if worker is None or self.sender() is not worker:
            return
        worker.wait()
        self._preview_thread = None
        current = self._preview_request
        token, source_id, path = worker.request
        if self.session.material_token is token:
            if current == worker.request:
                self._preview_request = None
                self.window.set_material_preview(source_id, worker.image, worker.error)
            else:
                self.window._materials.set_visible_thumbnail(source_id, path, worker.image, worker.error)
        worker.deleteLater()
        if self._preview_request is not None:
            self._start_material_preview()
        else:
            self._start_visible_thumbnail()

    def remove_material_selection(self) -> None:
        page = self.window._materials
        if self.busy or self.session.path is None:
            return
        self.remove_photos(page.selected_material_ids(), page._purpose)

    def remove_photos(self, source_ids, purpose) -> None:
        if self.busy or not source_ids or purpose not in ("base", "ha", "meteor"):
            return
        entries = {row["id"]: Path(row["path"]).name for row in (self.session.project or {}).get("sources", [])}
        listing = "\n".join(entries[item] for item in source_ids[:10])
        if len(source_ids) > 10:
            listing += tr("\n……共 {v0} 张", v0=len(source_ids))
        scope = {"base": tr("底图照片"), "ha": tr("Hα 照片"), "meteor": tr("流星照片")}[purpose]
        answer = QtWidgets.QMessageBox.question(
            self.window, tr("移出所选素材"),
            tr("从{scope}中移出所选 {v1} 张照片？\n\n{listing}\n\n共用素材仍保留另一用途及选区，只有当前用途的素材会移出工程。磁盘原片保持不变。", scope=scope, v1=len(source_ids), listing=listing),
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No,
        )
        if answer != QtWidgets.QMessageBox.Yes or self.busy:
            return
        try:
            self.session.remove_from_material_purpose(source_ids, purpose)
            self._refresh()
        except ProjectError as error:
            self.window.show_error(str(error))

    def relink_material_selection(self) -> None:
        page = self.window._materials
        ids = page.selected_material_ids()
        if len(ids) == 1:
            self.relink_photo(ids[0])

    def relink_photo(self, source_id) -> None:
        if self.busy or self.session.path is None:
            return
        source = next((row for row in (self.session.project or {}).get("sources", []) if row["id"] == source_id), None)
        if source is None:
            return
        name = Path(source["path"]).name
        start = Path(source["path"]).parent
        raw = source.get("original_path")
        if not Path(source["path"]).is_file() and raw and raw_input.needs_tiff(raw) and Path(raw).is_file():
            start = Path(raw)  # preselected, so confirming develops the missing TIFF again
        target, _ = QtWidgets.QFileDialog.getOpenFileName(
            self.window, tr("选择移动后的原照片"), str(start), photo_filters(),
        )
        if not target:
            return
        answer = QtWidgets.QMessageBox.question(
            self.window, tr("确认重关联照片"),
            tr("{v0}\n\n请确认选中了同一张原照片，未改变裁剪、方向或像素尺寸。尺寸相同不能证明照片相同。流星选区、外扩和羽化会保留，重新定位后请核对落点。Hα 图层会保留手工点位，需重新配准并采用。此前受影响的处理结果将失效。", v0=name),
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.No,
        )
        if answer != QtWidgets.QMessageBox.Yes or self.busy:
            return
        if raw_input.needs_tiff(target):
            self._relink_raw(source, target)
            return
        try:
            if self.session.relink_material(source_id, target):
                self._refresh()
        except ProjectError as error:
            self.window.show_error(str(error))

    def _relink_raw(self, source, raw) -> None:
        previous = Path(source["path"])
        try:
            before = self.session._backend.signature(previous)[1:] if previous.is_file() else None
        except (OSError, ValueError) as error:
            self.window.show_error(str(error))
            return

        def bind(items):
            item = items[0]
            try:
                if self.session.relink_material(
                        source["id"], item["path"], original_path=item["original_path"],
                        regenerated=self.session._backend.signature(item["path"])[1:] != before):
                    self._refresh()
            except (OSError, ValueError, ProjectError) as error:
                self.window.show_error(str(error))

        purpose = source.get("usage") if source.get("usage") in ("ha", "meteor") else "base"
        self.import_materials([raw], purpose, then=bind)

    @QtCore.pyqtSlot(str, str, list)
    def photo_action(self, name: str, purpose: str, source_ids: list) -> None:
        source_id = source_ids[0] if source_ids else ""
        if name == "add":
            self.choose_materials(purpose)
        elif name == "usage":
            self.set_material_usage(source_id, "meteor" if purpose == "base" else "base")
        elif name == "remove":
            self.remove_photos(source_ids, purpose)
        elif name in ("tick", "untick"):
            self.set_materials_enabled(source_ids, purpose, name == "tick")
        elif name == "relink":
            self.relink_photo(source_id)
        elif name == "review":
            self.window._materials.inspector.review_requested.emit(purpose)
        elif name == "report":
            self.show_last_import_report()

    def choose_save_as(self) -> None:
        if self.session.path is None or self.window._meteors.block_manual_draft():
            return
        if (self.busy or self.tasks.running or self._preview_thread is not None
                or self.meteors.running or self.meteors.pending is not None or self.exports.pending):
            self.window.show_error(tr("当前工程任务仍在运行，暂不能另存。"))
            return
        source = self.session.path
        suggested = source.with_name(source.stem + tr("-副本.mcproj"))
        target, _ = QtWidgets.QFileDialog.getSaveFileName(
            self.window, tr("另存项目"), str(suggested), tr("MeteorCraft 工程 (*.mcproj)"),
            options=QtWidgets.QFileDialog.DontConfirmOverwrite,
        )
        if not target:
            return
        was_dirty = self.session.dirty
        def finished(retirement, error):
            if error:
                self.window.show_error(tr("无法另存项目：{error}", error=error))
                return
            remember(PROJECT, target)
            self._first_save = None
            self._refresh()
            self.window.set_save_state(False, datetime.now().strftime("%H:%M"), confirmed_change=was_dirty)
            self.recovery.retire(retirement)

        if self.recovery._start(lambda: self.session.save_as(target), finished, loading=True):
            self.window.set_loading(True, tr("正在保存工程副本…"))

    def _material_menu(self, point):
        page = self.window._materials
        if self.busy:
            return
        index = page.table.indexAt(point)
        if not index.isValid():
            self._import_report_menu(page.table.viewport(), point)
            return
        if not page.table.selectionModel().isSelected(index):
            page.table.setCurrentIndex(index)
        menu = HoverMenu(page)
        menu.addAction(page.remove_materials_action)
        material = page.model.rows[index.row()]
        if len(page.selected_material_ids()) == 1 and not Path(material.path).is_file():
            menu.addAction(page.relink_material_action)
        menu.exec_(page.table.viewport().mapToGlobal(point))

    def _import_report_menu(self, widget, point):
        menu = HoverMenu(widget)
        menu.addAction(tr("查看上次导入报告…"), self.show_last_import_report)
        menu.exec_(widget.mapToGlobal(point))

    def show_last_import_report(self):
        project = self.session.project or {}
        report = project.get("meteorcraft_ui", {}).get("last_import_report", {})
        if not report and isinstance(project.get("import_report"), dict):
            old = project["import_report"]
            report = {"added": old.get("imported", 0), "issues": [
                {"path": item.get("name", ""), "reason": item.get("reason", "")}
                for item in old.get("skipped", []) if isinstance(item, dict)
            ]}
        caption = (tr("新增 {v0} 张 · 共用 {v1} 张 · 重复 {v2} 张", v0=report.get('added', 0), v1=report.get('shared', 0), v2=report.get('duplicates', 0))) if report else tr("此工程尚无已记录的导入报告。")
        self._show_import_issues(report.get("issues", []), title=tr("上次导入报告"), caption_text=caption)

    @QtCore.pyqtSlot()
    def new_project(self) -> None:
        if not self._may_leave():
            return
        token = self._take_recovery_retirement()
        folder = start_folder(PROJECT, self.session.path.parent if self.session.path else Path.home() / "Pictures")
        dialog = NewProjectDialog(self.window, default_directory=folder)

        def create(name: str, directory: str) -> None:
            try:
                self.session.create(name, directory)
                remember(PROJECT, directory)
                self._first_save = (self.session.path if name == tr("未命名项目") and Path(directory) == Path(folder) else None)
            except ProjectError as error:
                dialog.set_error(str(error))
                return
            dialog.accept()
            self._refresh()
            self.recovery.retire(token)

        dialog.create_requested.connect(create)
        dialog.exec_()

    @QtCore.pyqtSlot()
    def choose_project(self) -> None:
        self.recovery.choose_open()

    def choose_project_file(self) -> None:
        folder = start_folder(PROJECT, self.session.path.parent if self.session.path else Path.home() / "Pictures")
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self.window, tr("打开项目"), folder, tr("MeteorCraft 工程 (*.mcproj)"))
        if path:
            remember(PROJECT, path)
            self.open_project(path)

    def open_project(self, path: str | Path) -> bool:
        if not self._may_leave() or not network_paths.may_open(self.window, path):
            return False
        token = self._take_recovery_retirement()
        previous = self.session.material_token
        self.busy = True
        self.window.set_loading(True)
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            self.session.open(path)
            self._first_save = None
        except ProjectError as error:
            self.window.show_error(tr("无法打开项目：{error}", error=error))
            return False
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
            self.window.set_loading(False)
            self.busy = False
        self._refresh()
        if self.session.material_token is not previous:
            self.recovery.retire(token)
        return True

    @QtCore.pyqtSlot()
    def save(self) -> bool:
        if self.window._meteors.block_manual_draft():
            return False
        if self.session.path is None:
            return False
        if self.busy:
            self.window.show_error(tr("当前工程任务仍在运行，暂不能保存。"))
            return False
        was_dirty = self.session.dirty
        try:
            if self._first_save == self.session.path:
                target, _ = QtWidgets.QFileDialog.getSaveFileName(
                    self.window, tr("保存项目"), str(self.session.path), tr("MeteorCraft 工程 (*.mcproj)"),
                    options=QtWidgets.QFileDialog.DontConfirmOverwrite)
                if not target:
                    return False
                from .application.project_package import package_path
                if package_path(Path(target)).resolve() != self.session.path:
                    self.recovery.retire(self.session.save_as(target))
                    remember(PROJECT, target)
                    self._refresh()
                else:
                    self.session.save()
                self._first_save = None
            else:
                self.session.save()
        except ProjectError as error:
            self.window.show_error(tr("保存失败：{error}", error=error))
            return False
        self.window.set_save_state(False, datetime.now().strftime("%H:%M"), confirmed_change=was_dirty)
        return True

    @QtCore.pyqtSlot(str)
    def page_changed(self, page: str) -> None:
        if self.session.path is None:
            return
        try:
            self.session.set_last_page(page)
        except ProjectError as error:
            self.window.show_error(str(error))
            return
        self.window.set_save_state(self.session.dirty)
        self.reference_actions.restore_export_choice()
        if page == "meteors":
            self.ask_for_meteor_frames()

    def ask_for_meteor_frames(self) -> None:
        """Base + meteors mode: offer to add frames the first time the Meteors step is empty."""
        project = self.session.project or {}
        metadata = project.get("meteorcraft_ui")
        if (self.busy or not isinstance(metadata, dict) or metadata.get("workflow") != "base_meteors"
                or not project.get("reference")
                or any(s.get("usage") in ("meteor", "both") for s in project.get("sources", ()))):
            return
        dialog = MeteorFramesDialog(self.choose_meteor_folder, lambda: self.choose_materials("meteor"), self.window)
        dialog.finished.connect(dialog.deleteLater)
        dialog.open()

    def choose_meteor_folder(self) -> None:
        if self.busy or self.session.path is None:
            return
        folder = QtWidgets.QFileDialog.getExistingDirectory(self.window, tr("选择流星照片文件夹"), start_folder(SOURCE, self.session.path.parent))
        remember(SOURCE, folder)
        files = _collect_dropped_tiffs([Path(folder)]) if folder else []
        if files:
            kept, skipped = prefer_tiff(files)
            self.import_materials(kept, "meteor", skipped=skipped)

    @QtCore.pyqtSlot()
    def return_home(self) -> None:
        if self._may_leave():
            self.recovery.retire(self._take_recovery_retirement(), self._return_home)

    def _return_home(self):
        self._close_import_report()
        self.session.close()
        self.tasks.bind()
        self.window.show_home()

    @QtCore.pyqtSlot()
    def request_close(self) -> None:
        if self._may_leave():
            self.recovery.retire(self._take_recovery_retirement(), self._close_window)

    def _close_window(self):
        if self.meteors.detail is not None:
            self.meteors.detail.stop()
            self.meteors.dialog_detail.stop()
        self.stitching.detail.stop()
        self.stitching._stop_overview()
        self.window._ha.detail.stop()
        self.reference_actions.sky_masks.stop()  # a running QThread aborts the process if destroyed
        self._thumbnail_timer.stop()
        self._close_import_report()
        self.session.close()
        self.window.allow_close = True
        self.window.close()


def run(session: ProjectSession, project: Path | None = None) -> int:
    from threading import Thread
    from meteor_align.formal_workspace import recover_workspaces

    Thread(target=recover_workspaces, name="panorama-workspace-recovery", daemon=True).start()
    app = create_application()
    app.setApplicationName("MeteorCraft")
    from . import __version__
    app.setApplicationVersion(__version__)
    apply_theme(app, saved_theme())
    icon = Path(__file__).parent / "assets" / "meteorcraft-icon.svg"
    app.setWindowIcon(QtGui.QIcon(str(icon)))
    window = MainWindow()
    controller = ProjectController(session, window)
    app.aboutToQuit.connect(session.close)
    window.show()
    from .reopen import Reopen
    reopen = Reopen(controller)
    if reopen.crashed or project is not None:
        QtCore.QTimer.singleShot(0, lambda: reopen.start() or project is None or controller.open_project(project))
    else:
        QtCore.QTimer.singleShot(0, lambda: offer_working_folder(window))
    return app.exec_()
