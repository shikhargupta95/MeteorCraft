"""Application preferences, local help, and confirmed storage maintenance."""

from PyQt5.QtCore import QSize, Qt, QUrl, pyqtSignal
from PyQt5.QtGui import QDesktopServices
from PyQt5.QtWidgets import (
    QApplication, QButtonGroup, QCheckBox, QComboBox, QDialog, QFileDialog, QFormLayout, QHBoxLayout, QLabel, QLineEdit,
    QPlainTextEdit, QPushButton, QSizePolicy, QSpinBox, QStackedWidget, QVBoxLayout, QWidget,
)

from meteor_align import raw_input, raw_workspace
from meteor_align.i18n import LANGUAGES, language, tr
from .. import __version__
from .materials import detail_group
from .motion import highlight
from .theme import TOKENS
from .widgets import bind_glyph, frame, label, scroll_area
from .working_folder import gigabytes


SECTIONS = {
    "appearance": tr("外观"), "performance": tr("性能"), "storage": tr("缓存存储"), "about": tr("关于与帮助"),
}
MODES = {"auto": tr("自动（推荐）"), "eco": tr("省资源"), "custom": tr("自定义")}
SECTION_ICONS = {"appearance": "appearance", "performance": "performance", "storage": "storage", "about": "info"}
ADOBE_PAGE = "https://helpx.adobe.com/camera-raw/desktop/dng-and-file-formats/adobe-dng-converter.html"


def _button(text, action=None, role=None):
    button = QPushButton(text)
    if role:
        button.setProperty("role", role)
    if action is not None:
        button.clicked.connect(action)
    return button


def _segments(options, choose, icons=None):
    bar = frame("panoramaMode")
    row = QHBoxLayout(bar)
    row.setContentsMargins(3, 2, 3, 2)
    row.setSpacing(2)
    group = QButtonGroup(bar)
    buttons = {}
    for key, text in options.items():
        button = _button(text, lambda checked, value=key: choose(value), "panoramaMode")
        button.setCheckable(True)
        if icons:
            bind_glyph(button, icons[key], 16)
            button.setIconSize(QSize(16, 16))
        group.addButton(button)
        row.addWidget(button)
        buttons[key] = button
    return bar, buttons


def _card(title):
    card = frame("panel")
    box = QVBoxLayout(card)
    box.setContentsMargins(16, 12, 16, 14)
    box.setSpacing(9)
    box.addWidget(label(title, "tileTitle"))
    return card, box


def _form():
    form = QFormLayout()
    form.setHorizontalSpacing(12)
    form.setVerticalSpacing(8)
    form.setFieldGrowthPolicy(QFormLayout.AllNonFixedFieldsGrow)
    form.setLabelAlignment(Qt.AlignLeft | Qt.AlignVCenter)
    return form


def _spin(minimum, maximum, name, suffix=""):
    field = QSpinBox()
    field.setObjectName("settingsValue")
    field.setRange(minimum, maximum)
    field.setSuffix(suffix)
    field.setKeyboardTracking(False)
    field.setAccessibleName(name)
    field.setFixedWidth(114)
    return field


def _field_label(text):
    caption = label(text, "caption")
    caption.setFixedWidth(120)
    return caption


def _placeholder(text):
    button = _button(tr("即将推出") if text == "后续开发" else text)
    if text == "后续开发":
        button.setProperty("role", "comingSoon")
        button.setFixedHeight(TOKENS["badge_height"])
        button.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
    button.setEnabled(False)
    button.setToolTip(tr("后续开发"))
    return button


def _byte_text(size):
    if size < 1024:
        return tr("{size:,} 字节", size=size)
    scale, unit = (1024 ** 3, "GiB") if size >= 1024 ** 3 else (
        (1024 ** 2, "MiB") if size >= 1024 ** 2 else (1024, "KiB")
    )
    return tr("{v0:,.2f} {unit}（{size:,} 字节）", v0=size / scale, unit=unit, size=size)


class CleanupDialog(QDialog):
    def __init__(self, plan, parent):
        super().__init__(parent)
        self.setWindowTitle(tr("确认清理"))
        self.setModal(True)
        self.resize(760, 480)
        self.setMinimumSize(520, 330)
        box = QVBoxLayout(self)
        items = plan["items"]
        box.addWidget(label(tr("将清理 {v0} 个文件 · {v1}", v0=len(items), v1=_byte_text(plan['bytes'])), "tileTitle"))
        box.addWidget(label(plan["path"], "caption", wrap=True))
        files = QPlainTextEdit()
        files.setAccessibleName(tr("将要清理的文件"))
        files.setReadOnly(True)
        files.setLineWrapMode(QPlainTextEdit.NoWrap)
        files.setPlainText("\n".join(tr("{v0:,} 字节    {v1}", v0=item['bytes'], v1=item['path']) for item in items))
        box.addWidget(files, 1)
        buttons = QHBoxLayout()
        buttons.addStretch()
        cancel = _button(tr("取消"), self.reject)
        buttons.addWidget(cancel)
        self.confirm = _button(tr("确认清理"), self.accept, "taskStop")
        self.confirm.setAutoDefault(False)
        self.confirm.setDefault(False)
        buttons.addWidget(self.confirm)
        box.addLayout(buttons)
        cancel.setFocus(Qt.OtherFocusReason)


class StorageCard(QWidget):
    def __init__(self, title, kind, owner):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        card, box = _card(title)
        layout.addWidget(card)
        form = _form()
        box.addLayout(form)
        directory_widget = QWidget()
        directory_row = QHBoxLayout(directory_widget)
        directory_row.setContentsMargins(0, 0, 0, 0)
        directory_row.setSpacing(7)
        self.directory = QLineEdit()
        self.directory.setReadOnly(True)
        self.directory.setAccessibleName(tr("{title}目录", title=title))
        self.directory.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        directory_row.addWidget(self.directory, 1)
        location = _placeholder(tr("选择位置"))
        location.setToolTip(tr("当前版本使用固定目录，位置迁移后续开发。"))
        directory_row.addWidget(location)
        form.addRow(_field_label(tr("目录")), directory_widget)

        self.limit = _spin(10, 4769, tr("{title}容量上限", title=title), " MiB")
        form.addRow(_field_label(tr("容量上限")), self.limit)
        action_row = QHBoxLayout()
        action_row.setSpacing(7)
        self.calculate = _button(tr("计算占用"), lambda: owner.usage_requested.emit(kind))
        self.open = _button(tr("打开目录"), lambda: owner.directory_requested.emit(kind), "subtle")
        self.clean = _button(tr("清理…"), lambda: owner.cleanup_requested.emit(kind), "taskStop")
        for action in (self.calculate, self.open, self.clean):
            action_row.addWidget(action)
        action_row.addStretch()
        form.addRow(_field_label(tr("当前占用")), action_row)
        self.usage = label(role="caption", wrap=True)
        self.usage.setTextInteractionFlags(Qt.TextSelectableByMouse)
        box.addWidget(self.usage)
        self.usage.hide()

    def set_directory(self, directory):
        self.directory.setText(directory)
        self.directory.setCursorPosition(0)
        self.directory.setToolTip(directory)

    def set_usage(self, result):
        text = tr("已占用 {v0}", v0=_byte_text(result['bytes']))
        if "project_cache_bytes" in result:
            text += tr(" · 全项目占用 {v0}", v0=_byte_text(result['project_cache_bytes']))
        if "filesystem_free_bytes" in result:
            text += tr(" · 可用 {v0}", v0=_byte_text(result['filesystem_free_bytes']))
        changed = self.usage.text() != text
        self.usage.setText(text)
        self.usage.show()
        if changed:
            highlight(self.usage)

    def set_access(self, loaded, busy):
        self.limit.setEnabled(loaded and not busy)
        self.calculate.setEnabled(loaded and not busy)
        self.clean.setEnabled(loaded and not busy)
        self.open.setEnabled(loaded)


class _ClickedChoice(QComboBox):
    """For a choice saved at once: scrolling the page across it must not change it."""

    def wheelEvent(self, event):
        event.ignore()


def _jpeg_hint():
    """The "?" beside the frame format: what choosing JPEG can cost, shown on hover."""
    text = tr("实验功能。JPEG 只有 8 位，精度低于 16 位 TIFF。在 67 张照片的测试中，约四分之一的检测结果与 TIFF 不同：多为很暗的痕迹，但也漏掉过一条清晰可见的轨迹。大幅提亮时暗部还可能出现色阶。重要素材请用 TIFF。")
    mark = QLabel("?")
    mark.setObjectName("jpegHint")
    mark.setAccessibleName(tr("JPEG 精度说明"))
    mark.setAccessibleDescription(text)
    mark.setToolTip(f"<p>{text}</p>")  # rich text, so the tooltip wraps
    mark.setAlignment(Qt.AlignCenter)
    mark.setFixedSize(18, 18)
    mark.setStyleSheet("border: 1px solid palette(mid); border-radius: 9px;")
    mark.setCursor(Qt.WhatsThisCursor)
    return mark


class RawFolderCard(QWidget):
    """The working folder and the converter are applied at once, outside the page's save button."""

    def __init__(self, owner):
        super().__init__()
        self._busy = False
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        card, box = _card(tr("RAW／JPG 照片文件夹"))
        layout.addWidget(card)
        form = _form()
        box.addLayout(form)
        row = QHBoxLayout()
        row.setSpacing(7)
        self.directory = QLineEdit()
        self.directory.setReadOnly(True)
        self.directory.setAccessibleName(tr("RAW／JPG 照片文件夹"))
        self.directory.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        row.addWidget(self.directory, 1)
        self.change = _button(tr("更换文件夹…"), self._change)
        row.addWidget(self.change)
        form.addRow(_field_label(tr("目录")), row)
        self.free = label("—", "numeric")
        form.addRow(_field_label(tr("剩余空间")), self.free)
        actions = QHBoxLayout()
        actions.setSpacing(7)
        self.calculate = _button(tr("计算占用"), owner.raw_usage_requested.emit)
        self.open = _button(tr("打开目录"), self._open, "subtle")
        for action in (self.calculate, self.open):
            actions.addWidget(action)
        actions.addStretch()
        form.addRow(_field_label(tr("当前占用")), actions)
        self.usage = label(role="caption", wrap=True)
        box.addWidget(self.usage)
        self.usage.hide()
        self.state = label(role="error", wrap=True)
        box.addWidget(self.state)
        self.state.hide()
        box.addWidget(label(tr("更换文件夹只影响之后的转换；已转换的文件留在原处，软件不会删除。"), "caption", wrap=True))
        self.shadow_box = QCheckBox(tr("自动去除暗部偏紫"))
        self.shadow_box.clicked.connect(raw_workspace.set_fix_shadows)
        box.addWidget(self.shadow_box)
        box.addWidget(label(tr("只影响之后导入的 RAW 照片。"), "caption", wrap=True))
        self.calculate.setEnabled(False)
        self.open.setEnabled(False)
        self._converter(box)
        self._meteor_format(box)

    def _meteor_format(self, box):
        form = _form()
        box.addLayout(form)
        self.encoding = _ClickedChoice()
        self.encoding.setObjectName("settingsValue")
        self.encoding.setAccessibleName(tr("流星帧格式"))
        self.encoding.addItem(tr("TIFF，16 位（默认）"), raw_input.TIFF16)
        self.encoding.addItem(tr("JPEG（实验功能，约小 5 倍，8 位）"), raw_input.JPEG)
        self.encoding.activated.connect(lambda: self._set_encoding(self.encoding.currentData()))
        row = QHBoxLayout()
        row.setSpacing(7)
        row.addWidget(self.encoding, 1)
        row.addWidget(_jpeg_hint())
        form.addRow(_field_label(tr("流星帧格式")), row)
        box.addWidget(label(tr("只用于由 RAW 显影的流星帧；底图始终是 16 位 TIFF。已显影的文件不会改动。"),
                            "caption", wrap=True))

    def _set_encoding(self, encoding):
        try:
            raw_workspace.set_meteor_encoding(encoding)
        except ValueError as error:
            self.state.setText(str(error))
            self.state.show()
            return
        self.refresh()

    def _converter(self, box):
        form = _form()
        box.addLayout(form)
        self.decoder = _ClickedChoice()
        self.decoder.setObjectName("settingsValue")
        self.decoder.setAccessibleName(tr("RAW 解码"))
        self.decoder.addItem(tr("LibRaw 读不了时用 Adobe DNG Converter（建议）"), True)
        self.decoder.addItem(tr("仅使用 LibRaw"), False)
        self.decoder.activated.connect(lambda: self._set_converter(self.decoder.currentData()))
        form.addRow(_field_label(tr("RAW 解码")), self.decoder)
        row = QHBoxLayout()
        row.setSpacing(7)
        self.converter = QLineEdit()
        self.converter.setReadOnly(True)
        self.converter.setAccessibleName(tr("DNG 转换器"))
        self.converter.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        row.addWidget(self.converter, 1)
        self.browse = _button(tr("选择程序…"), self._browse_converter)
        row.addWidget(self.browse)
        form.addRow(_field_label(tr("DNG 转换器")), row)
        box.addWidget(label(tr("LibRaw 读不了的文件（如尼康高效压缩 NEF）需先由免费的 Adobe DNG Converter 转为临时 DNG。"),
                            "caption", wrap=True))
        self.download = _button(tr("打开 Adobe 下载页面"),
                                lambda: QDesktopServices.openUrl(QUrl(ADOBE_PAGE)), "subtle")
        box.addWidget(self.download, 0, Qt.AlignLeft)

    def _set_converter(self, enabled, path=None):
        try:
            raw_workspace.set_adobe_converter(enabled, path)
        except ValueError as error:
            self.state.setText(str(error))
            self.state.show()
            return
        self.refresh()

    def _browse_converter(self):
        chosen, _ = QFileDialog.getOpenFileName(
            self, tr("选择 Adobe DNG Converter"), str(raw_workspace.adobe_converter() or ""), tr("程序 (*.exe)"))
        if chosen:
            self._set_converter(True, chosen)

    def refresh(self):
        enabled = raw_workspace.adobe_enabled()
        converter = raw_workspace.adobe_converter()
        self.decoder.setCurrentIndex(self.decoder.findData(enabled))
        self.encoding.setCurrentIndex(self.encoding.findData(raw_workspace.meteor_encoding()))
        self.converter.setText(str(converter or ""))
        self.converter.setPlaceholderText(tr("未安装") if enabled else tr("未使用"))
        self.converter.setCursorPosition(0)
        self.converter.setToolTip(str(converter or ""))
        self.shadow_box.setChecked(raw_workspace.fix_shadows())
        folder = raw_workspace.saved_folder()
        available = raw_workspace.working_folder() is not None
        path = str(folder) if folder else ""
        if path != self.directory.text():
            self.usage.hide()
        self.directory.setText(path)
        self.directory.setPlaceholderText(tr("尚未选择"))
        self.directory.setCursorPosition(0)
        self.directory.setToolTip(path)
        free = raw_workspace.free_bytes(folder) if available else None
        self.free.setText("—" if free is None else gigabytes(free))
        self.state.setText(tr("之前选择的文件夹当前不可用（磁盘未连接或文件夹已删除）。"))
        self.state.setVisible(folder is not None and not available)
        self.calculate.setEnabled(available and not self._busy)
        self.open.setEnabled(available)

    def set_busy(self, busy):
        self._busy = busy
        self.calculate.setEnabled(self.open.isEnabled() and not busy)
        self.shadow_box.setEnabled(not busy)

    def set_usage(self, size):
        self.usage.setText(tr("文件夹内全部文件共 {size}", size=gigabytes(size)))
        self.usage.show()
        highlight(self.usage)

    def _change(self):
        current = raw_workspace.working_folder()
        chosen = QFileDialog.getExistingDirectory(
            self, tr("选择 RAW／JPG 照片文件夹"), str(current) if current else "")
        if not chosen:
            return
        try:
            raw_workspace.set_working_folder(chosen)
        except ValueError as error:
            self.state.setText(str(error))
            self.state.show()
            return
        self.refresh()

    def _open(self):
        folder = raw_workspace.working_folder()
        if folder is None or not QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder))):
            self.refresh()


class SettingsPage(QWidget):
    theme_requested = pyqtSignal(str)
    language_requested = pyqtSignal(str)
    save_requested = pyqtSignal(dict)
    usage_requested = pyqtSignal(str)
    cleanup_requested = pyqtSignal(str)
    raw_usage_requested = pyqtSignal()
    directory_requested = pyqtSignal(str)
    export_logs_requested = pyqtSignal()
    notices_requested = pyqtSignal()

    def __init__(self):
        super().__init__()
        self._saved = {}
        self._worker_busy = False
        self._project_busy = False
        self._backend_busy = False
        self._mode = "auto"
        self._updating = False
        outer = QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        content = QWidget()
        content.setMaximumWidth(720)
        outer.addWidget(content, 1)
        outer.addStretch(0)
        box = QVBoxLayout(content)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(8)
        self.tabs, self.sections = _segments(SECTIONS, self.select_section, SECTION_ICONS)
        self.tabs.setFixedHeight(TOKENS["toolbar_height"])
        box.addWidget(self.tabs, 0, Qt.AlignLeft)
        self.pages = QStackedWidget()
        self.pages.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Expanding)
        self._screens = {
            "appearance": self._appearance(), "performance": self._performance(),
            "storage": self._storage(), "about": self._about(),
        }
        for screen in self._screens.values():
            self.pages.addWidget(scroll_area(screen))
        box.addWidget(self.pages, 1)

        footer = QHBoxLayout()
        self.feedback = label(role="caption", wrap=True)
        self.feedback.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        footer.addWidget(self.feedback, 1)
        self.save_button = _button(tr("保存设置"), self._save, "primary")
        footer.addWidget(self.save_button)
        box.addLayout(footer)
        self.select_section("appearance")
        self._refresh_access()

    def _appearance(self):
        screen = QWidget()
        space = QVBoxLayout(screen)
        space.setContentsMargins(0, 0, 0, 0)
        card, box = _card(tr("工作台外观"))
        form = _form()
        themes, self.theme_choices = _segments(
            {"dark": tr("深色"), "light": tr("浅色")}, self.theme_requested.emit
        )
        themes.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        for button in self.theme_choices.values():
            button.setProperty("role", "themeChoice")
            button.setAccessibleName(tr("{v0}主题", v0=button.text()))
            button.setMinimumWidth(72)
        current = QApplication.instance().property("meteorcraftTheme") or "dark"
        self.theme_choices[current].setChecked(True)
        form.addRow(_field_label(tr("主题")), themes)
        langs, self.language_choices = _segments(LANGUAGES, self.language_requested.emit)
        langs.setSizePolicy(QSizePolicy.Maximum, QSizePolicy.Fixed)
        self.language_choices[language()].setChecked(True)
        form.addRow(_field_label(tr("语言")), langs)
        form.addRow(_field_label(tr("界面字体调整")), _placeholder("后续开发"))
        box.addLayout(form)
        space.addWidget(card)
        space.addStretch()
        return screen

    def _performance(self):
        screen = QWidget()
        space = QVBoxLayout(screen)
        space.setContentsMargins(0, 0, 0, 0)
        card, box = _card(tr("处理性能"))
        form = _form()
        self.mode_bar, self.modes = _segments(MODES, self._set_mode)
        form.addRow(_field_label(tr("模式")), self.mode_bar)
        self.worker_label = _field_label(tr("最大并发数"))
        self.workers = _spin(1, 32, tr("最大并发数"))
        self.workers.valueChanged.connect(self._changed)
        form.addRow(self.worker_label, self.workers)
        self.star_processes = QComboBox()
        self.star_processes.setObjectName("settingsValue")
        self.star_processes.setAccessibleName(tr("星点检测进程数"))
        self.star_processes.setFixedWidth(114)
        self.star_processes.setToolTip(tr("省资源模式下只使用 1 个进程。"))
        self.star_processes.currentIndexChanged.connect(self._changed)
        form.addRow(_field_label(tr("星点检测进程数")), self.star_processes)
        self.core_label = _field_label(tr("处理器核心"))
        self.core_use = QComboBox()
        self.core_use.setObjectName("settingsValue")
        self.core_use.setAccessibleName(tr("处理器核心"))
        for text, value in ((tr("自动（推荐）"), "split"), (tr("仅能效核"), "efficiency"), (tr("全部核心"), "all")):
            self.core_use.addItem(text, value)
        self.core_use.setToolTip(tr("自动：软件在能效核上运行，繁重计算在性能核上的独立进程中运行，崩溃后自动重试。\n"
                                    "仅能效核：较慢，最稳定。\n全部核心：由系统分配，在部分电脑上可能崩溃，风险自负。"))
        self.core_use.currentIndexChanged.connect(self._changed)
        form.addRow(self.core_label, self.core_use)
        self.star_limit = label("—", "numeric")
        self.star_limit.setToolTip(tr("本机核心数，以及按当前可用内存可同时运行的进程数"))
        form.addRow(_field_label(tr("本机并行上限")), self.star_limit)
        self.effective = label("—", "numeric")
        self.effective.setToolTip(tr("当前已保存设置在现有资源下的并行上限"))
        form.addRow(_field_label(tr("当前并行上限")), self.effective)
        box.addLayout(form)
        box.addWidget(label(tr("影响底图准备、采样等支持并行的步骤，实际并发受可用资源限制。"
                            "同时使用 Photoshop 时可选省资源。"), "caption", wrap=True))
        space.addWidget(card)
        card, box = _card(tr("设备与资源"))
        form = _form()
        self.gpu_sky = QCheckBox(tr("天空分割（DirectML）"))
        self.gpu_sky.setToolTip(tr("使用本机 GPU 计算天空概率图；设备不可用时自动使用 CPU。"))
        self.gpu_sky.toggled.connect(self._changed)
        form.addRow(_field_label(tr("GPU 加速")), self.gpu_sky)
        self.diagnostic_logging = QCheckBox(tr("详细运行记录"))
        self.diagnostic_logging.setToolTip(tr("关闭时只记录警告、错误和崩溃信息。排查问题时再开启。"))
        self.diagnostic_logging.toggled.connect(self._changed)
        form.addRow(_field_label(tr("诊断")), self.diagnostic_logging)
        box.addLayout(form)
        space.addWidget(card)
        space.addStretch()
        return screen

    def _storage(self):
        screen = QWidget()
        space = QVBoxLayout(screen)
        space.setContentsMargins(0, 0, 0, 0)
        space.setSpacing(10)
        self.storage = {
            "cache": StorageCard(tr("处理缓存"), "cache", self),
            "logs": StorageCard(tr("软件日志"), "logs", self),
        }
        self.raw_folder = RawFolderCard(self)
        space.addWidget(self.raw_folder)
        for card in self.storage.values():
            card.limit.valueChanged.connect(self._changed)
            space.addWidget(card)
        space.addWidget(label(tr("项目缓存总上限 5 GB（含处理缓存、软件日志及其他可再生缓存）。"), "caption", wrap=True))
        space.addWidget(label(tr("只清理确认清单中的受管缓存或日志。原片、项目依赖、校准、任务检查点和成品保留。"), "caption", wrap=True))
        space.addStretch()
        return screen

    def _about(self):
        screen = QWidget()
        space = QVBoxLayout(screen)
        space.setContentsMargins(0, 0, 0, 0)
        space.setSpacing(10)
        card, box = _card(tr("关于 MeteorCraft"))
        box.addWidget(label(tr("作者 门涯、EnderBull、Shikhar Gupta · 愿每一道划过夜空的微光都被妥善留存。"), wrap=True))
        box.addWidget(label(tr("版本 {__version__}", __version__=__version__)))
        box.addWidget(label(tr("星空全景拼接与流星合成"), "caption"))
        actions = QHBoxLayout()
        self.notices_button = _button(tr("第三方声明"), self.notices_requested.emit)
        actions.addWidget(self.notices_button)
        self.export_logs_button = _button(tr("导出日志"), self.export_logs_requested.emit)
        self.export_logs_button.setToolTip(tr("保存近期软件报错和运行记录到本地，不会上传。"))
        actions.addWidget(self.export_logs_button)
        actions.addStretch()
        box.addLayout(actions)
        space.addWidget(card)

        card, box = _card(tr("使用帮助"))
        for title, detail in (
            (tr("准备素材与底图"), tr("导入相机 RAW 或 8／16 位 RGB TIFF，确认底图或流星用途。底图照片可直接选择接片类型并检查构图。")),
            (tr("流星处理与导出"), tr("只需全景时可直接导出。合成流星时先采用底图，再检测、检查候选，最后检查范围与正式导出。")),
            (tr("保存工程"), tr("工程与预览、构图、遮罩等配套数据统一保存在单个 .mcproj 文件中，移动或备份只需保留该文件；原片保留在原位置。")),
        ):
            group, content = detail_group(title, expanded=False)
            content.addWidget(label(detail, "caption", wrap=True))
            box.addWidget(group)
        space.addWidget(card)
        space.addStretch()
        return screen

    def select_section(self, key):
        self.sections[key].setChecked(True)
        self.pages.setCurrentIndex(tuple(self._screens).index(key))
        self.save_button.setVisible(key in ("performance", "storage"))

    def _set_mode(self, mode):
        self._mode = mode
        self._refresh_access()

    def values(self):
        return {
            "performance_mode": self._mode,
            "max_workers": self.workers.value(),
            "star_processes": self.star_processes.currentData(),
            "gpu_sky": self.gpu_sky.isChecked(),
            "diagnostic_logging": self.diagnostic_logging.isChecked(),
            "core_use": self.core_use.currentData(),
            "cache_mb": self.storage["cache"].limit.value(),
            "logs_mb": self.storage["logs"].limit.value(),
        }

    def set_settings(self, record, preserve_draft=False):
        record = {"gpu_sky": True, "star_processes": "auto", "diagnostic_logging": False, "core_use": "split", **record}
        current = self.values()
        draft = {key: current[key] for key, value in self._saved.items() if current[key] != value}
        self._saved = {key: record[key] for key in current}
        values = {**self._saved, **draft} if preserve_draft else self._saved
        self._backend_busy = bool(record.get("busy"))
        self._updating = True
        self._mode = values["performance_mode"]
        self.modes[self._mode].setChecked(True)
        self.gpu_sky.setChecked(values["gpu_sky"])
        self.diagnostic_logging.setChecked(values["diagnostic_logging"])
        self.core_use.setCurrentIndex(self.core_use.findData(values["core_use"]))
        for item in (self.core_label, self.core_use):
            item.setVisible(bool(record.get("mixed_cores")))
        # workers() leaves one core free; keep an oversized saved value so loading never looks edited.
        self.workers.setRange(1, max(record["cores"] - 1, values["max_workers"], 1))
        self.workers.setValue(values["max_workers"])
        self._fill_star_processes(record["star_choices"], values["star_processes"])
        self.star_limit.setText(tr("{cores} 核 · 当前最多 {now} 个进程", cores=record["cores"], now=record["star_choices"][-1]))
        self.effective.setText(str(record["effective_workers"]))
        for kind, card in self.storage.items():
            card.limit.setValue(values[f"{kind}_mb"])
            card.set_directory(record[f"{kind}_dir"])
        self._updating = False
        self._refresh_access()

    def _fill_star_processes(self, choices, selected):
        self.star_processes.clear()
        self.star_processes.addItem(tr("自动"), "auto")
        # A value saved on a bigger machine stays visible; it is clamped when a job runs.
        for count in sorted({*choices, *([selected] if selected != "auto" else [])}):
            self.star_processes.addItem(str(count), count)
        self.star_processes.setCurrentIndex(self.star_processes.findData(selected))

    def set_usage(self, kind, record):
        self.storage[kind].set_usage(record)

    def set_worker_busy(self, busy):
        self._worker_busy = bool(busy)
        self._refresh_access()

    def set_project_busy(self, busy):
        self._project_busy = bool(busy)
        self._refresh_access()

    def set_backend_busy(self, busy):
        self._backend_busy = bool(busy)
        self._refresh_access()

    def set_message(self, text):
        changed = self.feedback.text() != text
        self.feedback.setText(text)
        if changed and text:
            highlight(self.feedback)

    def _changed(self):
        if not self._updating:
            self._refresh_access()

    def _refresh_access(self):
        loaded = bool(self._saved)
        busy = self._worker_busy or self._project_busy or self._backend_busy
        custom = self._mode == "custom"
        self.gpu_sky.setEnabled(loaded and not busy)
        self.diagnostic_logging.setEnabled(loaded and not busy)
        self.mode_bar.setEnabled(loaded and not busy)
        self.worker_label.setVisible(custom)
        self.workers.setVisible(custom)
        self.workers.setEnabled(loaded and not busy and custom)
        self.star_processes.setEnabled(loaded and not busy and self._mode != "eco")
        self.core_use.setEnabled(loaded and not busy)
        self.raw_folder.set_busy(self._worker_busy or self._project_busy)
        for card in self.storage.values():
            card.set_access(loaded, busy)
            card.calculate.setEnabled(loaded and not self._worker_busy and not self._project_busy)
        self.save_button.setEnabled(loaded and not busy and self.values() != self._saved)

    def _save(self):
        self.save_requested.emit({key: value for key, value in self.values().items() if value != self._saved.get(key)})
