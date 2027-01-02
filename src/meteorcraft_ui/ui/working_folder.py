"""Choose the raw working folder and confirm its disk use."""
import ctypes
import os
import shutil
import string
from pathlib import Path

from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtWidgets import QDialog, QFileDialog, QHBoxLayout, QLineEdit, QPushButton, QVBoxLayout

from meteor_align import raw_workspace
from meteor_align.i18n import tr
from .widgets import label

# A developed 24-megapixel photo takes 100–150 MB; 800 of them need about 100 GB.
PHOTO_BYTES = 150_000_000
LOW_SPACE = 100_000_000_000


def gigabytes(size):
    return f"{size / 1e9:,.1f} GB"


def _fixed_drives():
    if os.name != "nt":
        return []
    kernel = ctypes.windll.kernel32
    mask = kernel.GetLogicalDrives()
    roots = [f"{letter}:\\" for index, letter in enumerate(string.ascii_uppercase) if mask >> index & 1]
    return [root for root in roots if kernel.GetDriveTypeW(root) == 3]  # DRIVE_FIXED


def default_folder():
    """A MeteorCraft folder on the local drive with the most free space."""
    free = {}
    for root in _fixed_drives():
        try:
            free[root] = shutil.disk_usage(root).free
        except OSError:  # e.g. a locked drive
            continue
    home = Path.home()
    best = max(free, key=free.get, default=None)
    base = home if best is None or home.anchor.upper() == best else Path(best)
    return base / "MeteorCraft" / "TIFF"


def _existing(path):
    return next((str(item) for item in (path, *path.parents) if os.path.isdir(item)), "")


def _button(text, action, role=None, default=False):
    button = QPushButton(text)
    if role:
        button.setProperty("role", role)
    button.setAutoDefault(default)
    button.setDefault(default)
    button.clicked.connect(action)
    return button


def _dialog_layout(dialog, title):
    dialog.setWindowTitle(title)
    dialog.setFixedWidth(560)
    layout = QVBoxLayout(dialog)
    layout.setContentsMargins(24, 24, 24, 20)
    layout.setSpacing(10)
    layout.addWidget(label(title, "heading"))
    return layout


def _path_field(path=""):
    field = QLineEdit(str(path))
    field.setAccessibleName(tr("RAW／JPG 照片文件夹"))
    field.setCursorPosition(0)
    return field


class _Dialog(QDialog):
    def showEvent(self, event):
        super().showEvent(event)
        # Wrapped labels learn their height only at the shown width; drop the slack left by the first guess.
        QTimer.singleShot(0, lambda: self.resize(self.width(), self.layout().totalSizeHint().height()))


class WorkingFolderDialog(_Dialog):
    def __init__(self, parent=None, later=True):
        super().__init__(parent)
        layout = _dialog_layout(self, tr("选择 RAW／JPG 照片文件夹"))
        for text in (
            tr("RAW 和 JPG 照片会先转换为体积较大的 TIFF 文件，并保存在这个文件夹中。原始文件不会被修改。"),
            tr("一张 2400 万像素的照片约占 100–150 MB，800 张约需 100 GB。请选择空间充足的磁盘。"),
        ):
            layout.addWidget(label(text, wrap=True))
        if raw_workspace.adobe_enabled() and raw_workspace.adobe_converter() is None:
            layout.addWidget(label(tr("部分 RAW（如尼康高效压缩）还需免费的 Adobe DNG Converter，见“设置 › 缓存存储”。"),
                                   "caption", wrap=True))
        saved = raw_workspace.saved_folder()
        if saved is not None and raw_workspace.working_folder() is None:
            layout.addWidget(label(tr("之前选择的文件夹当前不可用（磁盘未连接或文件夹已删除）。"), "error", wrap=True))
        start = saved if saved is not None and os.path.isdir(saved.anchor) else default_folder()
        row = QHBoxLayout()
        row.setSpacing(8)
        self.field = _path_field(start)
        row.addWidget(self.field, 1)
        row.addWidget(_button(tr("浏览…"), self._browse))
        layout.addLayout(row)
        self.free = label(role="caption", wrap=True)
        layout.addWidget(self.free)
        self.warning = label(role="error", wrap=True)
        layout.addWidget(self.warning)
        self.error = label(role="error", wrap=True)
        layout.addWidget(self.error)
        buttons = QHBoxLayout()
        buttons.addStretch()
        buttons.addWidget(_button(tr("以后再说") if later else tr("取消"), self.reject))
        buttons.addWidget(_button(tr("使用此文件夹"), self.accept, "primary", default=True))
        layout.addLayout(buttons)
        self.field.textChanged.connect(self._update)
        self._update()

    def _update(self):
        self.error.hide()
        path = Path(self.field.text().strip())
        free = raw_workspace.free_bytes(path) if path.is_absolute() else None
        if free is None:
            self.free.setText(tr("无法读取该位置的剩余空间。"))
            self.warning.hide()
            return
        count = max(0, free - raw_workspace.RESERVE) // PHOTO_BYTES
        self.free.setText(tr("该磁盘剩余 {free}，按每张 150 MB 计算约可存放 {count:,} 张。", free=gigabytes(free), count=count))
        self.warning.setText(tr("剩余空间不足 100 GB，照片较多时可能放不下。"))
        self.warning.setVisible(free < LOW_SPACE)

    def _browse(self):
        path = Path(self.field.text().strip() or Path.home())
        chosen = QFileDialog.getExistingDirectory(self, tr("选择 RAW／JPG 照片文件夹"), _existing(path))
        if chosen:
            self.field.setText(str(Path(chosen)))

    def accept(self):
        path = Path(self.field.text().strip())
        try:
            if path.is_absolute():  # a relative path would be created under the working directory
                path.mkdir(parents=True, exist_ok=True)
            raw_workspace.set_working_folder(path)
        except (OSError, ValueError) as error:
            self.error.setText(str(error) if isinstance(error, ValueError)
                               else tr("无法创建文件夹：{path}", path=path))
            self.error.show()
            return
        super().accept()


class ConfirmFreeSpaceDialog(_Dialog):
    def __init__(self, count, size, parent=None):
        super().__init__(parent)
        layout = _dialog_layout(self, tr("释放空间"))
        for text in (
            tr("将清除 {count:,} 张未保留流星的照片的像素数据，释放约 {size}。工程中的对齐结果和取舍不变。",
               count=count, size=gigabytes(size)),
            tr("再次打开其中的照片时会自动从 RAW 重新显影，每张需要几秒钟。原始 RAW 文件必须保留在原处。"),
        ):
            layout.addWidget(label(text, wrap=True))
        layout.addWidget(label(tr("其他工程可能也在使用这个 RAW 照片文件夹里的同一批照片；如果原始 RAW 以后丢失，这些像素无法找回。"),
                               role="error", wrap=True))
        buttons = QHBoxLayout()
        buttons.addStretch()
        buttons.addWidget(_button(tr("取消"), self.reject, default=True))
        buttons.addWidget(_button(tr("释放空间"), self.accept, "primary"))
        layout.addLayout(buttons)


class ConfirmSpaceDialog(_Dialog):
    def __init__(self, count, required, folder, parent=None):
        super().__init__(parent)
        self.required, self.folder = required, folder
        layout = _dialog_layout(self, tr("转换照片"))
        self.summary = label(wrap=True)
        layout.addWidget(self.summary)
        self.field = _path_field()
        self.field.setReadOnly(True)
        layout.addWidget(self.field)
        self.warning = label(role="error", wrap=True)
        layout.addWidget(self.warning)
        self.count = count
        buttons = QHBoxLayout()
        buttons.addStretch()
        self.cancel = _button(tr("取消"), self.reject)
        self.proceed = _button(tr("开始转换"), self.accept)
        self.change = _button(tr("更换文件夹…"), self._change)
        for button in (self.cancel, self.proceed, self.change):
            buttons.addWidget(button)
        layout.addLayout(buttons)
        self._update()

    def _update(self):
        report = raw_workspace.space_report(self.required, self.folder)
        self.summary.setText(tr("照片：{count:,} 张\n需要空间：约 {required}，另需保留 {reserve} 供系统和拼接使用\n剩余空间：{free}\n保存到：",
                                count=self.count, required=gigabytes(report["required"]),
                                reserve=gigabytes(report["reserve"]), free=gigabytes(report["free"])))
        self.field.setText(str(self.folder))
        self.field.setToolTip(str(self.folder))
        self.field.setCursorPosition(0)
        enough = report["enough"]
        self.warning.setText(tr("磁盘空间不足。请更换文件夹或清理磁盘。"))
        self.warning.setVisible(not enough)
        self.change.setVisible(not enough)
        self.proceed.setText(tr("开始转换") if enough else tr("仍要继续"))
        # Going on without room is possible, but never what Enter does.
        preferred = self.proceed if enough else self.change
        for button, role in ((self.proceed, "primary" if enough else "taskStop"), (self.change, "primary")):
            button.setProperty("role", role)
            button.style().unpolish(button)
            button.style().polish(button)
        for button in (self.cancel, self.proceed, self.change):
            button.setAutoDefault(button is preferred)
            button.setDefault(button is preferred)
        preferred.setFocus(Qt.OtherFocusReason)

    def _change(self):
        if WorkingFolderDialog(self, later=False).exec_() == QDialog.Accepted:
            self.folder = raw_workspace.working_folder() or self.folder
            self._update()


def ensure_working_folder(window):
    """The chosen folder, asking for one when there is none. None when the user declines."""
    folder = raw_workspace.working_folder()
    if folder is not None:
        return folder
    if WorkingFolderDialog(window).exec_() == QDialog.Accepted:
        return raw_workspace.working_folder()
    try:
        raw_workspace.postpone()
    except OSError:
        pass  # only means the first-start question comes back
    return None


def offer_working_folder(window):
    """Ask once, at the first start; "Later" waits for the first raw import."""
    if raw_workspace.first_start():
        ensure_working_folder(window)


def confirm_space(window, count, required, folder):
    """Show what developing `count` raws needs against the free space. True to go on; too little space warns first.

    The user may change the folder here: after True, read working_folder() again.
    """
    return ConfirmSpaceDialog(count, required, folder, window).exec_() == QDialog.Accepted
