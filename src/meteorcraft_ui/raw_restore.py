"""Empty raw developments on request, and rebuild them with progress before a job that reads them."""
from pathlib import Path

from PyQt5 import QtCore, QtWidgets

from meteor_align import raw_frames, raw_workspace
from meteor_align.i18n import tr

from .application.processing_tasks import ProcessingThread
from .application.raw_restore import developed, free_plan, redevelop
from .ui.working_folder import ConfirmFreeSpaceDialog, gigabytes


def _restore(frames, progress, cancelled):
    hollow = {path: raw for path, raw in frames.items() if raw_frames.is_hollow(path)}
    folders = {}
    for path in hollow:
        folder = str(Path(path).parent)
        folders[folder] = folders.get(folder, 0) + max(0, Path(path).stat().st_size - raw_frames.allocated(path))
    for folder, required in folders.items():
        space = raw_workspace.space_report(required, folder)
        if not space["enough"]:
            raise ValueError(tr("磁盘空间不足，无法重新显影：需要 {need}，剩余 {free}。",
                                need=gigabytes(required + space["reserve"]), free=gigabytes(space["free"])))
    return raw_frames.restore(hollow, progress, cancelled) if hollow else []


def _wait(controller, parent, text, action):
    """Run action(progress, cancelled) on a thread behind a progress dialog; returns the finished worker."""
    dialog = QtWidgets.QProgressDialog(text, tr("取消"), 0, 0, parent)
    dialog.setWindowModality(QtCore.Qt.WindowModal)
    dialog.setAutoReset(False)
    dialog.setAutoClose(False)
    dialog.setMinimumDuration(600)
    worker = ProcessingThread(action)
    loop = QtCore.QEventLoop()

    def report(done, total, message):
        dialog.setMaximum(total)
        dialog.setValue(done)
        dialog.setLabelText(message)

    worker.progress.connect(report)
    worker.finished.connect(loop.quit)
    dialog.canceled.connect(worker.cancelled.set)
    busy, controller.busy = controller.busy, True
    try:
        dialog.setValue(0)
        worker.start()
        loop.exec_()
        worker.wait()
    finally:
        controller.busy = busy
        cancelled = worker.cancelled.is_set()
        dialog.close()  # closing also emits canceled
        dialog.deleteLater()
        if not cancelled:
            worker.cancelled.clear()
    return worker


def restore_shown(controller):
    """Only a meteor frame may stay emptied: the base and Hα photos are read by too much to ask at each use.

    One can still arrive emptied: undo, a restored snapshot, or another project that shares the raw folder
    and uses the photo as a meteor frame.
    """
    token = controller.session.material_token
    if controller.busy or token is None:
        QtCore.QTimer.singleShot(500, lambda: restore_shown(controller))  # opening or saving; look again after it
        return
    if getattr(controller, "raw_shown", (None, None))[0] is not token:
        controller.raw_shown = token, set()
    tried = controller.raw_shown[1]  # a photo that cannot be rebuilt is reported once, not at every refresh
    rows = [row for row in developed((controller.session.project or {}).get("sources", []))
            if row.get("usage") != "meteor" and row["path"] not in tried and raw_frames.is_hollow(row["path"])]
    if not rows:
        return
    tried.update(row["path"] for row in rows)
    if ensure(controller, rows):
        controller._refresh()


def free_space(controller):
    """The "free space" action: empty the developed frames that hold no meteor, after confirming."""
    if controller.busy or controller.recovery.capturing or controller.session.path is None:
        controller.window.show_error(tr("请等待当前操作结束。"))
        return
    session = controller.session
    project = session.project

    def plan(progress, cancelled):
        return free_plan(session, project)

    worker = _wait(controller, controller.window, tr("正在检查可释放的照片…"), plan)
    if worker.error or worker.cancelled.is_set():
        controller.window.show_error(worker.error)
        return
    offered = {row["path"] for row in worker.result}
    if not offered:
        QtWidgets.QMessageBox.information(controller.window, tr("释放空间"), tr("现在没有可以释放的照片。"))
        return
    confirm = ConfirmFreeSpaceDialog(len(offered), sum(row["bytes"] for row in worker.result), controller.window)
    try:
        if confirm.exec_() != QtWidgets.QDialog.Accepted:
            return
    finally:
        confirm.deleteLater()
    if controller.busy or controller.recovery.capturing:  # something started while the dialog was open
        controller.window.show_error(tr("请等待当前操作结束。"))
        return
    project = session.project

    def empty(progress, cancelled):
        rows = [row for row in free_plan(session, project) if row["path"] in offered]  # checked again
        freed = count = 0
        for index, row in enumerate(rows):
            if cancelled():
                break
            try:
                freed += raw_frames.hollow(row["path"])
                count += 1
            except OSError as error:
                raise ValueError(tr("无法释放空间，此磁盘可能不支持；其余照片保持原样：{v0}", v0=error)) from error
            progress(index + 1, len(rows), tr("正在释放空间…"))
        return count, freed

    worker = _wait(controller, controller.window, tr("正在释放空间…"), empty)
    controller.window.show_error(worker.error)
    controller._refresh()
    if worker.result:
        count, freed = worker.result
        QtWidgets.QMessageBox.information(
            controller.window, tr("释放空间"),
            tr("已释放 {count} 张照片的空间，共 {size}。", count=count, size=gigabytes(freed)))


def reset_stitch(controller, rows):
    """Redevelop the base photos and forget the saved stitch; True when a fresh preview may start."""
    count = len(developed(rows))
    message = (tr("将从 RAW 重新显影 {count} 张底图照片，丢弃已保存的相机解、曝光解和预览，然后从头拼接。"
                  "流星取舍和导出的文件保留。如果显影结果与原来不同，需要重新生成并采用底图，相关流星帧需要重新对齐。",
                  count=count) if count else
               tr("将丢弃已保存的相机解、曝光解和预览，然后从头拼接。流星取舍和导出的文件保留。"))
    answer = QtWidgets.QMessageBox.question(
        controller.window, tr("重置拼接"), message,
        QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel, QtWidgets.QMessageBox.Cancel)
    if answer != QtWidgets.QMessageBox.Yes or controller.busy or controller.recovery.capturing:
        return False
    worker = _wait(controller, controller.window, tr("正在重新显影…"),
                   lambda progress, cancelled: redevelop(rows, progress, cancelled))
    if worker.cancelled.is_set() or worker.error:
        controller.window.show_error(worker.error)
        return False
    try:
        for source_id, path in worker.result.items():
            controller.session.relink_material(source_id, path, regenerated=True)
        controller.session.reset_stitch()
    except Exception as error:
        controller.window.show_error(str(error))
        return False
    controller._refresh()
    return True


def ensure(controller, rows):
    """True when every photo among `rows` has its pixels; False when the job must not start.

    Waits on the GUI thread behind a progress dialog, which stays hidden while there is nothing to do.
    """
    frames = {row["path"]: row["original_path"] for row in developed(rows)}
    if not frames:
        return True
    if getattr(controller, "restoring", False):  # this wait runs events, which must not start a second one
        return False
    parent = QtWidgets.QApplication.activeModalWidget() or controller.window
    controller.restoring = True
    try:
        worker = _wait(controller, parent, tr("正在重新显影已释放空间的照片…"),
                       lambda progress, cancelled: _restore(frames, progress, cancelled))
    finally:
        controller.restoring = False
    cancelled = worker.cancelled.is_set()
    if worker.error:
        controller.window.show_error(worker.error)
        return False
    results = worker.result
    changed = [row for row in results if "changed" in row]
    errors = [row["error"] for row in results if "error" in row]
    if errors or cancelled:
        for row in changed:
            raw_frames.discard_changed(row)
        if errors:
            controller.window.show_error("\n".join(errors[:5]))
        return False
    if not changed:
        return True
    _publish_changed(controller, parent, rows, changed)
    return False


def _publish_changed(controller, parent, rows, changed):
    """A different picture is put in place only once the user knows it has to be aligned again."""
    names = "\n".join(Path(row["path"]).name for row in changed[:10])
    answer = QtWidgets.QMessageBox.question(
        parent, tr("需要重新对齐"),
        tr("{count} 张照片重新显影后的画面与原来不同。替换后需要重新对齐这些照片；已做的取舍会保留。\n\n{names}",
           count=len(changed), names=names),
        QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.Cancel, QtWidgets.QMessageBox.Cancel)
    if answer != QtWidgets.QMessageBox.Yes:
        for row in changed:
            raw_frames.discard_changed(row)
        return
    ids = {row["path"]: row["id"] for row in rows}
    try:
        for row in changed:
            raw_frames.publish_changed(row)
            controller.session.relink_material(ids[row["path"]], row["path"], regenerated=True)
    except Exception as error:
        controller.window.show_error(str(error))
    else:
        controller.window.show_error(tr("照片已替换，请重新进行星点对齐后再继续。"))
    controller._refresh()
