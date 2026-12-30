"""Meteor page checklists: the radiant's selection, and each frame's alignment outcome."""
from pathlib import PureWindowsPath

from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import QDoubleSpinBox, QGridLayout, QPushButton, QVBoxLayout, QWidget

from meteor_align.duplicate_meteors import same_meteors
from meteor_align.i18n import tr
from meteor_align.radiant import MIN_INLIERS
from .checklist import CheckList, PhotoTree
from .photo_card import PhotoTools
from .materials import detail_group
from .radiant_list import RadiantList
from .widgets import WrappedButton, label, set_action_height


def _failed(source):
    return source.get("status") == "待处理" and bool(source.get("error"))


def _name(key, source):
    return PureWindowsPath(source.get("path", "")).name or key


def _position(ra_dec):
    return tr("赤经 {ra:.1f}° 赤纬 {dec:+.1f}°", ra=ra_dec[0], dec=ra_dec[1])


def radiant_summary(radiant):
    if not radiant["found"]:
        return tr("未找到辐射点，未自动选择：{reason}", reason=radiant.get("reason", ""))
    position = _position((radiant["ra_deg"], radiant["dec_deg"]))
    if radiant.get("user"):
        lines = [tr("手动设置的辐射点 {position}", position=position),
                 tr("成员 {inliers} 条 / 候选 {count} 条", inliers=radiant["inliers"], count=radiant["candidates"])]
        if radiant["inliers"] < MIN_INLIERS:
            lines.append("⚠ " + tr("只有 {count} 条轨迹与此辐射点相符（至少 {needed} 条才算可信）",
                                   count=radiant["inliers"], needed=MIN_INLIERS))
    else:
        lines = [tr("辐射点 {position} ± {sigma:.1f}°", position=position, sigma=radiant["sigma_deg"][0]),
                 tr("成员 {inliers} 条 / 候选 {count} 条 · 随机轨迹第 99 百分位 {p99:.0f}",
                    inliers=radiant["inliers"], count=radiant["candidates"], p99=radiant["p99"])]
    if radiant.get("antipode"):
        other = _position(radiant["antipode"])
        lines.append(tr("方向未测定，已按你的选择；另一个对跖点：{position}", position=other) if radiant.get("picked")
                     else tr("方向未测定，也可能是对跖点：{position}", position=other))
    return "\n".join(lines)


def _ticked(radiant):
    """The radiant_id numbers whose members are selected."""
    rows = (radiant or {}).get("radiants")
    if rows is None:  # saved before radiants were listed: only the main one was selected
        return {1}
    return {number for number, row in enumerate(rows, 1) if row["ticked"]}


def _reason(candidate, found, ticked=frozenset((1,))):
    distance = candidate.get("radiant_distance_deg")
    number = candidate.get("radiant_id")
    if candidate.get("star_trail"):
        text = tr("疑似恒星拖线，未参与辐射点计算")
    elif number == 1:
        text = tr("辐射点成员 · 偏差 {distance:.1f}°", distance=distance)
    elif number:
        text = tr("辐射点 {number} 成员 · 偏差 {distance:.1f}°", number=number, distance=distance)
    elif found and distance is not None:
        text = tr("偶现流星（非主辐射点） · 偏差 {distance:.1f}°", distance=distance)
    else:
        text = tr("尚无辐射点依据，请人工选择")
    lines = [text]
    if number and candidate.get("auto") and candidate.get("decision") != "accepted":
        lines.append(tr("落在底图之外，未自动选中") if number in ticked else tr("该辐射点未勾选"))
    if candidate.get("manual"):
        lines.append(tr("手动选择"))
    if not candidate.get("target"):
        lines.append(tr("超出投影范围"))
    return "\n".join(lines)


def _not_meteor_reason(code):
    return {"star_smear": tr("星点拖影"), "satellite": tr("卫星"), "aircraft": tr("飞机")}.get(code, code)


def duplicate_names(sources):
    """{row key: names of the frames of another camera that show the same meteor}."""
    items, names, width = [], {}, 0
    for source_id, source in sources.items():
        alignment = source.get("stitch_alignment") or {}
        width = (alignment.get("chart") or {}).get("size", [width])[0]
        for item in alignment.get("candidates") or ():
            key = f"{source_id}\n{item['id']}"
            names[key] = PureWindowsPath(source.get("path", "")).stem or source_id
            items.append((key, source.get("path", ""), item))
    return {key: ", ".join(dict.fromkeys(names[other] for other in others))
            for key, others in same_meteors(items, width).items()}


def candidate_rows(sources, radiant, *, not_meteors=False, same=None):
    """Meteor rows, or the rows ruled out as not meteors. Numbers count every candidate of the frame."""
    found = bool(radiant and radiant["found"])
    ticked = _ticked(radiant)
    rows = []
    for source_id, source in sources.items():
        alignment = source.get("stitch_alignment") or {}
        for number, item in enumerate(alignment.get("candidates") or (), 1):
            code = item.get("not_meteor")
            if bool(code) != not_meteors:
                continue
            name, tip = f"{_name(source_id, source)} · #{number}", _reason(item, found, ticked) if not code else ""
            if code:
                name = f"{name} · {_not_meteor_reason(code)}"
                tip = tr("判定为非流星（{reason}），未参与辐射点计算；勾选后按流星合成", reason=_not_meteor_reason(code))
            key = f"{source_id}\n{item['id']}"
            if same and key in same:
                name = f"{name}\n{tr('与 {name} 为同一流星', name=same[key])}"
                tip += "\n" + tr("另一台相机也拍到了这条流星。此标记不会改变勾选；若两条都勾选，合成图中可能出现轻微重影。")
            rows.append((key, name, item.get("decision") == "accepted",
                         "ok" if item.get("radiant_id") in ticked else "neutral", tip))
    return rows


def frame_rows(sources):
    rows = []
    for source_id, source in sources.items():
        checked = bool(source.get("meteor_enabled", source.get("enabled", True)))
        text, status = _name(source_id, source), "neutral"
        tip = source.get("path", "")
        p95 = (source.get("metrics") or {}).get("holdout_p95_px")
        if not checked:
            tip = tr("未参与流星处理")
        elif _failed(source):
            status, tip = "warning", source["error"]
        elif source.get("stitch_alignment") and p95 is not None:
            status, text = "ok", tr("{name} · P95 {p95:.1f} px", name=text, p95=p95)
        else:
            tip = tr("尚未对齐")
        rows.append((source_id, text, checked, status, tip))
    return rows


def frame_folders(sources):
    return {key: str(PureWindowsPath(source.get("path", "")).parent) for key, source in sources.items()}


class MeteorLists(QWidget):
    candidate_toggled = pyqtSignal(str, str, bool)
    frame_toggled = pyqtSignal(str, bool)
    retry_requested = pyqtSignal()
    free_space_requested = pyqtSignal()
    radiant_requested = pyqtSignal(dict)  # {"user": [RA, Dec] or None}, {"prefer": [RA, Dec]} or {"tick": [n, bool]}

    def __init__(self):
        super().__init__()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.radiants = RadiantList()
        self.radiants.toggled.connect(lambda index, on: self.radiant_requested.emit({"tick": [index, on]}))
        outer.addWidget(self.radiants)
        self.radiant_card, radiant = detail_group(tr("流星辐射点"))
        self.summary = label(role="caption", wrap=True)
        self.summary.setToolTip(tr("勾选决定哪些流星进入合成。未计入天顶引力与周日光行差（通常小于 1°）。"))
        radiant.addWidget(self.summary)
        self._radiant = self._shown_position = None
        entry = QGridLayout()
        self.ra, self.dec = QDoubleSpinBox(), QDoubleSpinBox()
        for row, (field, name, low, high) in enumerate(((self.ra, tr("赤经（°）"), 0, 360),
                                                        (self.dec, tr("赤纬（°）"), -90, 90))):
            field.setRange(low, high)
            field.setDecimals(2)
            field.setAccessibleName(name)
            entry.addWidget(label(name, "caption"), row, 0)
            entry.addWidget(field, row, 1)
        entry.setColumnStretch(1, 1)
        radiant.addLayout(entry)
        self.set_position = QPushButton(tr("按此辐射点选择"))
        self.use_antipode = QPushButton(tr("改用对跖点"))
        self.automatic = QPushButton(tr("恢复自动辐射点"))
        for button, action in (
                (self.set_position, lambda: {"user": [self.ra.value(), self.dec.value()]}),
                (self.use_antipode, lambda: {"prefer": self._radiant["antipode"]}),
                (self.automatic, lambda: {"user": None})):
            set_action_height(button)
            button.clicked.connect(lambda _, action=action: self.radiant_requested.emit(action()))
            radiant.addWidget(button)
        self.candidates = CheckList(tr("流星候选"))
        radiant.addWidget(self.candidates)
        self.not_meteors_title = label(tr("非流星"), "caption")
        radiant.addWidget(self.not_meteors_title)
        self.not_meteors = CheckList(tr("非流星"))
        radiant.addWidget(self.not_meteors)
        outer.addWidget(self.radiant_card)
        self.frames_card, frames = detail_group(tr("流星照片"))
        self.frames = PhotoTree(tr("流星照片"))
        frames.addWidget(self.frames)
        self.frame_tools = PhotoTools(frames, self.frames, "meteor", tr("添加流星照片…"))
        self.retry = QPushButton(tr("重试失败照片"))
        set_action_height(self.retry)
        frames.addWidget(self.retry)
        self.release = WrappedButton()
        self.release.hide()
        self.release.clicked.connect(lambda _: self.free_space_requested.emit())
        frames.addWidget(self.release)
        outer.addWidget(self.frames_card)
        for checklist in (self.candidates, self.not_meteors):
            checklist.toggled.connect(lambda key, checked: self.candidate_toggled.emit(*key.split("\n", 1), checked))
        self.frames.toggled.connect(self.frame_toggled)
        self.retry.clicked.connect(self.retry_requested)

    def set_release(self, count, size):
        """Offer to empty frames without a kept meteor; hidden when there is none."""
        self.release.setText(tr("释放空间：{count} 张未保留流星，约 {size}…", count=count, size=size))
        self.release.setVisible(bool(count))

    def refresh(self, selected, photos, radiant):
        """`selected` are the participating sources, `photos` every meteor source."""
        self.radiants.refresh(radiant)
        rows = candidate_rows(selected, radiant, same=duplicate_names(selected))
        self.candidates.set_rows(rows)
        self.candidates.setVisible(bool(rows))
        others = candidate_rows(selected, radiant, not_meteors=True)
        self.not_meteors.set_rows(others)
        self.not_meteors.setVisible(bool(others))
        self.not_meteors_title.setVisible(bool(others))
        self.summary.setText(radiant_summary(radiant) if radiant else "")
        self.summary.setVisible(bool(radiant))
        self._radiant = radiant
        record = radiant or {}
        position = ((record["ra_deg"], record["dec_deg"]) if record.get("found") else record.get("user"))
        if position and position != self._shown_position:  # a refresh must not overwrite what is being typed
            self.ra.setValue(position[0])
            self.dec.setValue(position[1])
        self._shown_position = position
        self.use_antipode.setVisible(bool(record.get("antipode")))
        self.automatic.setVisible(bool(record.get("user")))
        self.radiant_card.setVisible(bool(rows or others or radiant))
        self.frames.set_rows(frame_rows(photos), frame_folders(photos))
        self.frames_card.setVisible(bool(photos))
        self.retry.setVisible(any(_failed(source) for source in selected.values()))
