"""Count, add button and per-photo actions around a tick list, so every step manages its own photos."""

from PyQt5.QtCore import QObject, Qt, QTimer, pyqtSignal
from PyQt5.QtWidgets import QMenu

from meteor_align.i18n import tr
from .widgets import WrappedButton, label, set_action_height


class PhotoTools(QObject):
    """action(name, purpose, source_id): add, usage (switch base/meteor), remove, relink, review or report."""

    action = pyqtSignal(str, str, str)

    def __init__(self, layout, checklist, purpose, add_text):
        super().__init__(checklist)
        self.checklist, self.purpose, self.busy = checklist, purpose, False
        self.count = label(role="caption", wrap=True)
        layout.insertWidget(max(0, layout.indexOf(checklist)), self.count)
        self.add = WrappedButton(add_text)
        set_action_height(self.add)
        self.add.clicked.connect(lambda: self.action.emit("add", purpose, ""))
        layout.insertWidget(layout.indexOf(checklist) + 1, self.add)
        checklist.setContextMenuPolicy(Qt.CustomContextMenu)
        checklist.customContextMenuRequested.connect(self._menu)
        checklist.setToolTip(tr("右键可改用途、移出工程或重关联原照片。"))
        self._timer = QTimer(self)  # one recount per batch of row changes, also for 800 rows
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.recount)
        model = checklist.model()
        for signal in (model.rowsInserted, model.rowsRemoved, model.modelReset, model.dataChanged):
            signal.connect(lambda *_: self._timer.start(0))
        self.recount()

    def recount(self):
        items = [self.checklist.item(i) for i in range(self.checklist.count())]
        checked = sum(item.checkState() == Qt.Checked for item in items)
        self.count.setText(tr("共 {total} 张 · 已勾选 {checked} 张", total=len(items), checked=checked)
                           if items else tr("还没有照片"))
        self.checklist.setVisible(bool(items))

    def set_busy(self, busy):
        self.busy = busy
        self.add.setEnabled(not busy)
        self.checklist.setEnabled(not busy)

    def menu_for(self, source_id):
        menu = QMenu(self.checklist)
        switch = tr("改作流星照片") if self.purpose == "base" else tr("改作底图照片")
        entries = [("remove", tr("移出工程…")), ("relink", tr("重关联原照片…")), ("usage", switch)] if source_id else []
        if self.purpose == "meteor":
            entries.append(("review", tr("复核照片类型…")))
        entries.append(("report", tr("查看上次导入报告…")))
        for name, text in entries:
            item = menu.addAction(text)
            item.setEnabled(not self.busy or name == "report")
            item.triggered.connect(lambda _=False, name=name: self.action.emit(name, self.purpose, source_id or ""))
        return menu

    def _menu(self, point):
        item = self.checklist.itemAt(point)
        menu = self.menu_for(item.data(Qt.UserRole) if item else "")
        menu.exec_(self.checklist.viewport().mapToGlobal(point))
        menu.deleteLater()
