"""Count, add button and per-photo actions around a tick list, so every step manages its own photos."""

from PyQt5.QtCore import QObject, Qt, QTimer, pyqtSignal
from PyQt5.QtGui import QKeySequence
from PyQt5.QtWidgets import QHBoxLayout, QMenu, QShortcut

from meteor_align.i18n import tr
from .checklist import PhotoTree
from .widgets import WrappedButton, label, set_action_height


class PhotoTools(QObject):
    """action(name, purpose, source_ids): add, tick, untick, remove, usage (switch base/meteor), relink, review
    or report. A tick decides whether a photo takes part; the selection only says which rows an action is for."""

    action = pyqtSignal(str, str, list)

    def __init__(self, layout, checklist, purpose, add_text):
        super().__init__(checklist)
        self.checklist, self.purpose, self.busy = checklist, purpose, False
        self.count = label(role="caption", wrap=True)
        layout.insertWidget(max(0, layout.indexOf(checklist)), self.count)
        self.add = WrappedButton(add_text)
        set_action_height(self.add)
        self.add.clicked.connect(lambda: self.action.emit("add", purpose, []))
        layout.insertWidget(layout.indexOf(checklist) + 1, self.add)
        buttons = QHBoxLayout()
        self.select_all, self.deselect, self.remove = (
            WrappedButton(text) for text in (tr("全选"), tr("取消选择"), tr("移出")))
        for button, act in ((self.select_all, checklist.selectAll), (self.deselect, checklist.clearSelection),
                            (self.remove, self.remove_selected)):
            set_action_height(button)
            button.clicked.connect(lambda _=False, act=act: act())
            buttons.addWidget(button, 1)
        layout.insertLayout(layout.indexOf(checklist) + 1, buttons)
        delete = QShortcut(QKeySequence(Qt.Key_Delete), checklist, context=Qt.WidgetShortcut)
        delete.activated.connect(self.remove_selected)
        checklist.itemSelectionChanged.connect(lambda: self._timer.start(0))
        if isinstance(checklist, PhotoTree):
            checklist.folder_toggled.connect(lambda ids, on: self.action.emit("tick" if on else "untick", purpose, ids))
        checklist.setContextMenuPolicy(Qt.CustomContextMenu)
        checklist.customContextMenuRequested.connect(self._menu)
        checklist.setToolTip(tr("Ctrl 或 Shift 选择多张照片，Delete 移出工程。右键可查看更多操作。"))
        self._timer = QTimer(self)  # one recount per batch of row changes, also for 800 rows
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.recount)
        model = checklist.model()
        for signal in (model.rowsInserted, model.rowsRemoved, model.modelReset, model.dataChanged):
            signal.connect(lambda *_: self._timer.start(0))
        self.recount()

    def recount(self):
        ticks, selected = self.checklist.states(), len(self.checklist.selected_keys())
        text = tr("共 {total} 张 · 已勾选 {checked} 张", total=len(ticks), checked=sum(ticks.values()))
        if selected:
            text += tr(" · 已选择 {count} 张", count=selected)
        self.count.setText(text if ticks else tr("还没有照片"))
        self.checklist.setVisible(bool(ticks))
        for button in (self.select_all, self.deselect, self.remove):
            button.setVisible(bool(ticks))
        self.select_all.setEnabled(not self.busy and selected < len(ticks))
        self.deselect.setEnabled(not self.busy and selected > 0)
        self.remove.setEnabled(not self.busy and selected > 0)

    def remove_selected(self):
        ids = self.checklist.selected_keys()
        if ids and not self.busy:
            self.action.emit("remove", self.purpose, ids)

    def set_busy(self, busy):
        self.busy = busy
        self.add.setEnabled(not busy)
        self.checklist.setEnabled(not busy)
        self.recount()

    def menu_for(self, source_ids):
        menu = QMenu(self.checklist)
        switch = tr("改作流星照片") if self.purpose == "base" else tr("改作底图照片")
        entries = []
        if len(source_ids) == 1:
            entries = [("remove", tr("移出工程…"))]
            if self.purpose != "ha":
                entries += [("relink", tr("重关联原照片…")), ("usage", switch)]
        elif source_ids:
            count = len(source_ids)
            entries = [("tick", tr("勾选所选 {count} 张", count=count)),
                       ("untick", tr("取消勾选所选 {count} 张", count=count)),
                       ("remove", tr("移出所选 {count} 张…", count=count))]
        if self.purpose == "meteor":
            entries.append(("review", tr("复核照片类型…")))
        if self.purpose != "ha":
            entries.append(("report", tr("查看上次导入报告…")))
        for name, text in entries:
            item = menu.addAction(text)
            item.setEnabled(not self.busy or name == "report")
            item.triggered.connect(lambda _=False, name=name: self.action.emit(name, self.purpose, source_ids))
        return menu

    def _menu(self, point):
        item = self.checklist.itemAt(point)
        if item and not item.isSelected():
            self.checklist.clearSelection()
            item.setSelected(True)
        menu = self.menu_for(self.checklist.selected_keys() if item else [])
        if not menu.isEmpty():
            menu.exec_(self.checklist.viewport().mapToGlobal(point))
        menu.deleteLater()
