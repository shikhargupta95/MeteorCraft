"""Rebuild emptied raw developments, with progress, before a job that reads them."""
from pathlib import Path

from PyQt5 import QtCore, QtWidgets

from meteor_align import raw_frames, raw_workspace
from meteor_align.i18n import tr

from .application.processing_tasks import ProcessingThread
from .application.raw_restore import developed
from .ui.working_folder import gigabytes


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


def ensure(controller, rows):
    """True when every photo among `rows` has its pixels; False when the job must not start.

    Waits on the GUI thread behind a progress dialog, which stays hidden while there is nothing to do.
    """
    frames = {row["path"]: row["original_path"] for row in developed(rows)}
    if not frames:
        return True
    parent = QtWidgets.QApplication.activeModalWidget() or controller.window
    dialog = QtWidgets.QProgressDialog(tr("正在重新显影已释放空间的照片…"), tr("取消"), 0, 0, parent)
    dialog.setWindowModality(QtCore.Qt.WindowModal)
    dialog.setAutoReset(False)
    dialog.setAutoClose(False)
    dialog.setMinimumDuration(600)
    worker = ProcessingThread(lambda progress, cancelled: _restore(frames, progress, cancelled))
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
        dialog.close()
        dialog.deleteLater()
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
