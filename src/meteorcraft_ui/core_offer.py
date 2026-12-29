"""Offer to keep all work on the efficiency cores after a native crash or repeated worker crashes."""
from PyQt5 import QtCore, QtWidgets

from meteor_align import cores
from meteor_align.i18n import tr

from . import diagnostics


class CoreOffer(QtCore.QObject):
    def __init__(self, controller):
        super().__init__(controller)
        self.controller = controller
        self._seen = -1 if diagnostics.native_crash_last_run else 0
        self._timer = QtCore.QTimer(self)
        self._timer.setInterval(2000)
        self._timer.timeout.connect(self._tick)
        if cores.layout():
            self._timer.start()

    def _tick(self):
        controller = self.controller
        if (cores.fallbacks == self._seen or controller.busy or controller.tasks.running
                or QtWidgets.QApplication.activeModalWidget()):
            return
        self._timer.stop()  # ask at most once per run
        try:
            if cores.mode() == "efficiency":
                return
            answer = QtWidgets.QMessageBox.question(
                controller.window, tr("改用能效核？"),
                tr("性能核上的处理多次崩溃，或软件上次运行时崩溃。\n\n"
                   "仅使用能效核处理速度较慢，但可能避免再次崩溃。可随时在“设置 › 性能”中改回。"),
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No, QtWidgets.QMessageBox.Yes)
            if answer == QtWidgets.QMessageBox.Yes:
                from meteor_align.storage import save_config
                save_config({"core_use": "efficiency"})
                cores.pin_app()
        except (OSError, ValueError) as error:
            controller.window.show_error(str(error))
