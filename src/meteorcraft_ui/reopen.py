"""Bring back the project that was open when the app crashed, from its last automatic snapshot if it has one."""
import os
from pathlib import Path

from PyQt5 import QtCore

from meteor_align.i18n import tr

from .recovery import _available_recovery_path
from .watch import REOPEN, SESSION


class Reopen:
    def __init__(self, controller):
        self.controller = controller
        self.file = Path(os.environ[SESSION]) if os.environ.get(SESSION) else None
        self.crashed = os.environ.pop(REOPEN, None) is not None
        self._written = None
        if self.file is None:
            return
        self._timer = QtCore.QTimer()
        self._timer.setInterval(1000)
        self._timer.timeout.connect(self._note)
        if not self.crashed:
            self._timer.start()

    def _note(self):
        path = str(self.controller.session.path or "")
        if path != self._written:
            try:
                self.file.write_text(f"{path}\n{os.getpid()}" if path else "", encoding="utf-8")
                self._written = path
            except OSError:  # only the automatic reopening depends on it
                self._timer.stop()

    def start(self):
        """Reopen after a crash. False when there is nothing to reopen."""
        try:
            text = self.file.read_text(encoding="utf-8") if self.crashed and self.file else ""
        except (OSError, ValueError):
            text = ""
        if self.file is not None:
            self._timer.start()
        if not text:
            return False
        path, _, pid = text.rpartition("\n")
        source, recovery = Path(path), self.controller.recovery

        def listed(rows, error):
            # Only what the crashed process wrote: another session's snapshot may be older than the saved project.
            row = next((row for row in rows or () if row["can_restore"] and str(row["pid"]) == pid
                        and Path(row["source_path"]) == source), None)
            if row is not None:
                target = _available_recovery_path(source)  # a new file next to the project; nothing is overwritten
                recovery.restore(row["id"], target)
                message = tr("软件意外退出后已重新打开，未保存的修改已恢复到新工程：{name}", name=target.name)
            elif source.is_file():
                if not self.controller.open_project(source):
                    return
                message = tr("软件意外退出后已重新打开工程。崩溃时正在进行的操作需重新开始。")
            else:
                return
            self._tell(message)

        return recovery._start(recovery._service().list_snapshots, listed)

    def _tell(self, message):
        """Show it when the restore is over; a failed restore keeps its own error."""
        controller = self.controller
        if not controller.busy:
            if self.controller.session.path is not None:
                controller.window.show_error(message)
            return
        QtCore.QTimer.singleShot(300, lambda: self._tell(message))
