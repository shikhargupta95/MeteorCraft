"""A checklist whose rows carry a verdict: a status colour and the reason for it."""

from PyQt5.QtCore import QEvent, QSignalBlocker, Qt, pyqtSignal
from PyQt5.QtGui import QColor
from PyQt5.QtWidgets import QAbstractItemView, QListWidget, QListWidgetItem

from .theme import TOKENS

_STATUS = {"warning": "st_err", "ok": "st_ok", "neutral": None}
_ROWS = 8  # taller lists scroll


class CheckList(QListWidget):
    """Rows are (key, label, checked, status, tooltip). Disable the widget while the caller is busy."""

    toggled = pyqtSignal(str, bool)

    def __init__(self, accessible_name="", parent=None):
        super().__init__(parent)
        self.setAccessibleName(accessible_name)
        self.setSelectionMode(QAbstractItemView.NoSelection)  # a selection highlight would hide the status colour
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setTextElideMode(Qt.ElideMiddle)
        self.itemChanged.connect(lambda item: self.toggled.emit(
            item.data(Qt.UserRole), item.checkState() == Qt.Checked))

    def set_rows(self, rows):
        rows = list(rows)
        with QSignalBlocker(self):
            # Update in place for the same keys: keeps the scroll position, and is safe from within `toggled`.
            if [row[0] for row in rows] != [self.item(i).data(Qt.UserRole) for i in range(self.count())]:
                self.clear()
                for row in rows:
                    item = QListWidgetItem(self)
                    item.setData(Qt.UserRole, row[0])
                    item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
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
