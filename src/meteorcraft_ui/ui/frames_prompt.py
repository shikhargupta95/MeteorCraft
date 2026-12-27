"""Ask for meteor frames when the Meteors step is opened without any."""
from PyQt5.QtWidgets import QDialog, QHBoxLayout, QPushButton, QVBoxLayout

from meteor_align.i18n import tr
from .widgets import label, set_action_height


class MeteorFramesDialog(QDialog):
    def __init__(self, add_folder, add_files, parent=None):
        super().__init__(parent)
        self.setObjectName("addMeteorFrames")
        self.setWindowTitle(tr("添加流星照片"))
        self.setWindowModality(2)  # application modal
        layout = QVBoxLayout(self)
        layout.addWidget(label(tr("底图已就绪。请添加带流星的照片，之后自动进入流星处理。"), wrap=True))
        row = QHBoxLayout()
        row.addStretch()
        self.later, self.files, self.folder = (QPushButton(text) for text in
                                               (tr("稍后"), tr("添加文件…"), tr("添加文件夹…")))
        self.folder.setProperty("role", "primary")
        for button, action in ((self.later, None), (self.files, add_files), (self.folder, add_folder)):
            set_action_height(button)
            row.addWidget(button)
            button.clicked.connect(self.accept if action else self.reject)
            if action:
                button.clicked.connect(lambda _=False, action=action: action())
        layout.addLayout(row)
        self.setMinimumWidth(420)
