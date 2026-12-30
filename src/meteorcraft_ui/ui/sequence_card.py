"""Base step, sequence mode: pick which frame of the sequence is the base."""
import os
from pathlib import Path

from PyQt5.QtCore import Qt, pyqtSignal
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import QComboBox, QVBoxLayout, QWidget

from meteor_align.i18n import tr
from .checklist import PhotoTree
from .materials import detail_group
from .meteor_lists import frame_folders, frame_rows
from .photo_card import PhotoTools
from .widgets import WrappedButton, label, set_action_height

SKY_DEGREES_PER_HOUR = 15.04


class SequenceCard(QWidget):
    use_frame = pyqtSignal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        card, layout = detail_group(tr("序列帧"))
        outer.addWidget(card)
        self.frames = QComboBox()
        self.frames.setAccessibleName(tr("序列帧"))
        self.frames.setMinimumContentsLength(1)
        self.frames.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)  # no 800-row width scan
        layout.addWidget(self.frames)
        layout.addWidget(label(tr("序列模式默认用中间帧作底图。需要时可换一帧，或另行上传底图；定好后进入下一步。"),
                               role="caption", wrap=True))
        self.thumbnail = label()  # the selected frame, shown before it is made the base
        self.thumbnail.setAlignment(Qt.AlignCenter)
        self.thumbnail.setMinimumWidth(1)  # the pixmap must not set the panel's width
        self._image = None
        self.thumbnail.hide()
        layout.addWidget(self.thumbnail)
        self.coverage = label(role="caption", wrap=True)
        layout.addWidget(self.coverage)
        self.use = WrappedButton(tr("用所选帧作底图"))
        set_action_height(self.use)
        layout.addWidget(self.use)
        self.photos = PhotoTree(tr("流星照片"))
        layout.addWidget(self.photos)
        self.tools = PhotoTools(layout, self.photos, "meteor", tr("添加序列帧…"))
        self.frames.currentIndexChanged.connect(self._describe)
        self.use.clicked.connect(lambda: self.use_frame.emit(self.frames.currentData()))
        self._paths, self._base, self._busy, self._times = [], "", False, {}
        self._raws = {}
        self.hide()

    def set_project(self, project):
        metadata = project.get("meteorcraft_ui")
        sequence = isinstance(metadata, dict) and metadata.get("workflow") == "sequence"
        photos = {s["id"]: s for s in project.get("sources", ()) if s.get("usage") in ("meteor", "both")} if sequence else {}
        paths = sorted((s["path"] for s in photos.values()), key=lambda p: Path(p).name.lower())
        self._raws = {s["path"]: s["original_path"] for s in photos.values() if s.get("original_path")}
        self.photos.set_rows(frame_rows(photos), frame_folders(photos))
        base = os.path.normcase(str(project.get("reference") or ""))
        if paths != self._paths or base != self._base:
            self._paths, self._base = paths, base
            self.frames.blockSignals(True)
            self.frames.clear()
            for path in paths:
                self.frames.addItem(Path(path).name, path)
            current = next((i for i, p in enumerate(paths) if os.path.normcase(p) == base), len(paths) // 2)
            self.frames.setCurrentIndex(current if paths else -1)
            self.frames.blockSignals(False)
            self._describe()
        self.setVisible(bool(paths))

    def show_frame(self, image):
        """Thumbnail of the selected frame; None hides it (nothing selected, or it is the base already)."""
        self._image = image
        if image is None or image.isNull():
            self.thumbnail.clear()
            self.thumbnail.hide()
            return
        # Height depends on the image only, so a narrower panel cannot make the scrollbar flicker.
        self.thumbnail.setFixedHeight(image.size().scaled(240, 160, Qt.KeepAspectRatio).height())
        self._scale_thumbnail()
        self.thumbnail.show()

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self._scale_thumbnail()

    def _scale_thumbnail(self):
        if self._image is not None and not self._image.isNull():
            width = max(1, min(240, self.width() - 24))  # 24: the card's side margins
            self.thumbnail.setPixmap(QPixmap.fromImage(
                self._image.scaled(width, 160, Qt.KeepAspectRatio, Qt.SmoothTransformation)))

    def raw_of(self, path):
        """The raw a frame was developed from, or None."""
        return self._raws.get(path)

    @property
    def candidate(self):
        """The selected frame when it is not the base, else None."""
        path = self.frames.currentData()
        return path if path and os.path.normcase(path) != self._base else None

    def set_busy(self, busy):
        self._busy = busy
        self.tools.set_busy(busy)
        self._enable()

    def _enable(self):
        path = self.frames.currentData()
        self.use.setEnabled(not self._busy and bool(path) and os.path.normcase(path) != self._base)
        self.frames.setEnabled(not self._busy)

    def _time(self, path):
        if path not in self._times:
            from meteor_align.panorama_control_geometry import _capture_time
            try:
                self._times[path] = _capture_time(path)
            except (OSError, ValueError):
                return None
        return self._times[path]

    def _rotation(self, index):
        """Largest sky rotation between one frame and either end of the sequence, in degrees."""
        times = [self._time(self._paths[i]) for i in (0, index, -1)]
        if None in times:
            return None
        return max(abs(times[1] - times[0]), abs(times[2] - times[1])) / 3600 * SKY_DEGREES_PER_HOUR

    def _describe(self):
        self._enable()
        index = self.frames.currentIndex()
        if index < 0:
            self.coverage.setText("")
            return
        degrees = self._rotation(index)
        if degrees is None:
            text = tr("照片缺少拍摄时间，无法估计覆盖范围。中间帧通常覆盖最好。")
        else:
            text = tr("所选帧与序列首尾最多相差 {degrees}° 天空旋转，相差越小，覆盖的流星越多。", degrees=round(degrees))
            middle = self._rotation(len(self._paths) // 2)
            if middle is not None and degrees > middle + 1:
                text += " " + tr("注意：中间帧只相差 {degrees}°。", degrees=round(middle))
        if not any(os.path.normcase(p) == self._base for p in self._paths) and self._base:
            text += " " + tr("当前底图不在序列中。")
        self.coverage.setText(text)
