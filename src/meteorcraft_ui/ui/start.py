"""Step 1: choose how to work; each way asks only for its own input."""

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtWidgets import QHBoxLayout, QVBoxLayout, QWidget

from meteor_align.i18n import tr
from .widgets import HomeTile, label


class StartPage(QWidget):
    sequence_requested = pyqtSignal()
    base_requested = pyqtSignal()

    def __init__(self):
        super().__init__()
        self.setFocusPolicy(Qt.ClickFocus)
        outer = QVBoxLayout(self)
        outer.addStretch(2)
        row = QHBoxLayout()
        row.setSpacing(16)
        row.addStretch()
        self.sequence = HomeTile("open", tr("连续序列"), tr("选一个文件夹，中间一张作底图。"), width=330, height=170)
        self.base = HomeTile("new", tr("底图＋流星"), tr("先定底图，再添加流星照片。"), width=330, height=170)
        for tile, signal in ((self.sequence, self.sequence_requested), (self.base, self.base_requested)):
            tile.clicked.connect(lambda _=False, signal=signal: signal.emit())
            row.addWidget(tile)
        row.addStretch()
        outer.addLayout(row)
        outer.addSpacing(16)
        hint = label(tr("第 1 步：选择工作方式，也可把文件夹拖到这里。支持相机 RAW 与 8／16 位 RGB TIFF，原片只读。"), "muted", wrap=True)
        hint.setAlignment(Qt.AlignCenter)
        outer.addWidget(hint)
        self.status = label(role="caption", wrap=True)
        self.status.setAlignment(Qt.AlignCenter)
        outer.addWidget(self.status)
        outer.addStretch(3)

    def set_project(self, mode, total):
        names = {"sequence": tr("连续序列"), "base_meteors": tr("底图＋流星")}
        self.status.setText(tr("当前工程：{mode} · {total} 张照片", mode=names[mode], total=total) if mode in names else "")

    def set_busy(self, busy):
        self.sequence.setEnabled(not busy)
        self.base.setEnabled(not busy)
