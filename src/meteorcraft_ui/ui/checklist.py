"""Checklists whose rows carry a verdict: a status colour and the reason for it."""

from pathlib import PureWindowsPath

from PyQt5.QtCore import QEvent, QSignalBlocker, Qt, pyqtSignal
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import QAbstractItemView, QListWidget, QListWidgetItem, QTreeWidget, QTreeWidgetItem

from .theme import TOKENS

_STATUS = {"warning": "st_err", "ok": "st_ok", "neutral": None}
_ROWS = 8  # taller lists scroll


class CheckList(QListWidget):
    """Rows are (key, label, checked, status, tooltip). Disable the widget while the caller is busy."""

    toggled = pyqtSignal(str, bool)

    def __init__(self, accessible_name="", parent=None, *, selectable=False):
        super().__init__(parent)
        self.setObjectName("photoList" if selectable else "")
        self.setAccessibleName(accessible_name)
        self._flags = Qt.ItemIsEnabled | Qt.ItemIsUserCheckable | (Qt.ItemIsSelectable if selectable else Qt.NoItemFlags)
        # A selection highlight hides the status colour, so only lists with actions on several rows have one.
        self.setSelectionMode(QAbstractItemView.ExtendedSelection if selectable else QAbstractItemView.NoSelection)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setTextElideMode(Qt.ElideMiddle)
        self.itemChanged.connect(lambda item: self.toggled.emit(
            item.data(Qt.UserRole), item.checkState() == Qt.Checked))

    def set_rows(self, rows):
        rows = list(rows)
        with QSignalBlocker(self):
            # Update in place for the same keys: keeps the scroll position, and is safe from within `toggled`.
            if [row[0] for row in rows] != [self.item(i).data(Qt.UserRole) for i in range(self.count())]:
                position = self.verticalScrollBar().value()
                self.clear()
                for row in rows:
                    item = QListWidgetItem(self)
                    item.setData(Qt.UserRole, row[0])
                    item.setFlags(self._flags)
                self.verticalScrollBar().setValue(position)
            for index, (_, text, checked, status, tooltip) in enumerate(rows):
                item = self.item(index)
                item.setText("⚠ " + text if status == "warning" else text)  # not by colour alone
                item.setCheckState(Qt.Checked if checked else Qt.Unchecked)
                item.setToolTip(tooltip)
                item.setData(Qt.UserRole + 1, status)
        self._paint()
        if rows:
            shown = range(min(len(rows), _ROWS))  # a row can carry a second line
            self.setFixedHeight(sum(map(self.sizeHintForRow, shown)) + 2 * self.frameWidth())

    def states(self):
        """{key: ticked} in list order."""
        items = map(self.item, range(self.count()))
        return {item.data(Qt.UserRole): item.checkState() == Qt.Checked for item in items}

    def selected_keys(self):
        return [self.item(row).data(Qt.UserRole) for row in sorted(map(self.row, self.selectedItems()))]

    def _paint(self):
        with QSignalBlocker(self):
            for index in range(self.count()):
                item = self.item(index)
                token = _STATUS[item.data(Qt.UserRole + 1)]
                item.setData(Qt.ForegroundRole, QColor(TOKENS[token]) if token else None)

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.PaletteChange:  # the colours follow a theme switch
            self._paint()


def _folder_names(folders):
    """The shortest distinct name of each folder: its own, or its full path when two share a name."""
    names = [PureWindowsPath(folder).name or folder for folder in folders]
    return {folder: name if names.count(name) == 1 else folder for folder, name in zip(folders, names)}


class PhotoTree(QTreeWidget):
    """CheckList's rows under their folders. Selecting or ticking a folder applies to its photos."""

    toggled = pyqtSignal(str, bool)
    folder_toggled = pyqtSignal(list, bool)  # the folder's keys

    def __init__(self, accessible_name="", parent=None):
        super().__init__(parent)
        self.setObjectName("photoList")
        self.setAccessibleName(accessible_name)
        self.setHeaderHidden(True)
        self.setUniformRowHeights(True)
        self.setIndentation(13)
        self.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setTextElideMode(Qt.ElideMiddle)
        self._layout, self._adjusting = [], False
        self.itemChanged.connect(self._changed)
        self.itemExpanded.connect(self._fit)
        self.itemCollapsed.connect(self._fit)

    def _folders(self):
        return [self.topLevelItem(i) for i in range(self.topLevelItemCount())]

    def _photos(self):
        return [folder.child(i) for folder in self._folders() for i in range(folder.childCount())]

    def count(self):
        return sum(folder.childCount() for folder in self._folders())

    def states(self):
        """{key: ticked} in list order."""
        return {item.data(0, Qt.UserRole): item.checkState(0) == Qt.Checked for item in self._photos()}

    def selected_keys(self):
        return [item.data(0, Qt.UserRole) for item in self._photos() if item.isSelected()]

    def set_rows(self, rows, folders):
        """`folders` gives the folder path of each row's key."""
        groups = {}
        for row in rows:
            groups.setdefault(folders[row[0]], []).append(row)
        layout = [(folder, [row[0] for row in members]) for folder, members in groups.items()]
        with QSignalBlocker(self):
            if layout != self._layout:
                collapsed = {item.data(0, Qt.UserRole) for item in self._folders() if not item.isExpanded()}
                position = self.verticalScrollBar().value()
                self.clear()
                for folder, keys in layout:
                    parent = QTreeWidgetItem(self)
                    parent.setData(0, Qt.UserRole, folder)
                    parent.setToolTip(0, folder)
                    for item, key in [(parent, folder), *((QTreeWidgetItem(parent), key) for key in keys)]:
                        item.setData(0, Qt.UserRole, key)
                        item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable | Qt.ItemIsSelectable)
                    parent.setExpanded(folder not in collapsed)
                self._layout = layout
                self.verticalScrollBar().setValue(position)
            names = _folder_names(list(groups))
            for parent, (folder, members) in zip(self._folders(), groups.items()):
                ticked = sum(row[2] for row in members)
                parent.setText(0, f"{names[folder]} ({len(members)})")
                parent.setCheckState(0, Qt.Checked if ticked == len(members) else
                                     Qt.PartiallyChecked if ticked else Qt.Unchecked)
                for index, (_, text, checked, status, tooltip) in enumerate(members):
                    item = parent.child(index)
                    item.setText(0, "⚠ " + text if status == "warning" else text)  # not by colour alone
                    item.setCheckState(0, Qt.Checked if checked else Qt.Unchecked)
                    item.setToolTip(0, tooltip)
                    item.setData(0, Qt.UserRole + 1, status)
        self._paint()
        self._fit()
        self.viewport().update()

    def _fit(self, *_):
        shown = len(self._layout) + sum(item.childCount() for item in self._folders() if item.isExpanded())
        if shown:
            self.setFixedHeight(min(shown, _ROWS + 2) * self.sizeHintForRow(0) + 2 * self.frameWidth())

    def _changed(self, item):
        ticked = item.checkState(0) == Qt.Checked
        if item.parent() is None:
            self.folder_toggled.emit([item.child(i).data(0, Qt.UserRole) for i in range(item.childCount())], ticked)
        else:
            self.toggled.emit(item.data(0, Qt.UserRole), ticked)

    def selectionChanged(self, selected, deselected):
        super().selectionChanged(selected, deselected)
        if self._adjusting:
            return
        self._adjusting = True
        try:
            released = [self.itemFromIndex(index) for index in deselected.indexes()]
            parents = {id(item.parent()): item.parent() for item in released if item is not None and item.parent()}
            for folder in filter(None, map(self.itemFromIndex, selected.indexes())):
                if folder.parent() is None:
                    self._select_photos(folder, True)
            for item in filter(None, released):
                if item.parent() is None and id(item) not in parents:  # the folder alone was released
                    self._select_photos(item, False)
            for folder in parents.values():  # a folder is highlighted only while all its photos are
                folder.setSelected(False)
        finally:
            self._adjusting = False

    @staticmethod
    def _select_photos(folder, on):
        for index in range(folder.childCount()):
            folder.child(index).setSelected(on)

    def _paint(self):
        with QSignalBlocker(self):
            for item in self._photos():
                token = _STATUS[item.data(0, Qt.UserRole + 1)]
                item.setData(0, Qt.ForegroundRole, QColor(TOKENS[token]) if token else None)

    def changeEvent(self, event):
        super().changeEvent(event)
        if event.type() == QEvent.PaletteChange and hasattr(self, "_layout"):
            self._paint()
