"""Meteor page checklists: the radiant's selection, and each frame's alignment outcome."""
from pathlib import PureWindowsPath

from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import QPushButton, QVBoxLayout, QWidget

from meteor_align.i18n import tr
from .checklist import CheckList
from .materials import detail_group
from .widgets import label, set_action_height


def _failed(source):
    return source.get("status") == "待处理" and bool(source.get("error"))


def _name(key, source):
    return PureWindowsPath(source.get("path", "")).name or key


def _position(ra_dec):
    return tr("赤经 {ra:.1f}° 赤纬 {dec:+.1f}°", ra=ra_dec[0], dec=ra_dec[1])


def radiant_summary(radiant):
    if not radiant["found"]:
        return tr("未找到辐射点，未自动选择：{reason}", reason=radiant.get("reason", ""))
    lines = [tr("辐射点 {position} ± {sigma:.1f}°", position=_position((radiant["ra_deg"], radiant["dec_deg"])),
                sigma=radiant["sigma_deg"][0]),
             tr("成员 {inliers} 条 / 候选 {count} 条 · 随机轨迹第 99 百分位 {p99:.0f}",
                inliers=radiant["inliers"], count=radiant["candidates"], p99=radiant["p99"])]
    if radiant.get("antipode"):
        lines.append(tr("方向未测定，也可能是对跖点：{position}", position=_position(radiant["antipode"])))
    second = radiant.get("second")
    if second:
        lines.append(tr("第二辐射点 {position}（{count} 条，未自动选中）",
                        position=_position((second["ra_deg"], second["dec_deg"])), count=second["inliers"]))
    return "\n".join(lines)


def _reason(candidate, found):
    distance = candidate.get("radiant_distance_deg")
    if candidate.get("star_trail"):
        text = tr("疑似恒星拖线，未参与辐射点计算")
    elif candidate.get("radiant_id") == 1:
        text = tr("辐射点成员 · 偏差 {distance:.1f}°", distance=distance)
    elif candidate.get("radiant_id") == 2:
        text = tr("第二辐射点成员 · 未自动选中")
    elif found and distance is not None:
        text = tr("偶现流星（非主辐射点） · 偏差 {distance:.1f}°", distance=distance)
    else:
        text = tr("尚无辐射点依据，请人工选择")
    lines = [text]
    if candidate.get("radiant_id") == 1 and candidate.get("auto") and candidate.get("decision") != "accepted":
        lines.append(tr("落在底图之外，未自动选中"))
    if candidate.get("manual"):
        lines.append(tr("手动选择"))
    if not candidate.get("target"):
        lines.append(tr("超出投影范围"))
    return "\n".join(lines)


def candidate_rows(sources, radiant):
    found = bool(radiant and radiant["found"])
    rows = []
    for source_id, source in sources.items():
        alignment = source.get("stitch_alignment") or {}
        for number, item in enumerate(alignment.get("candidates") or (), 1):
            rows.append((f"{source_id}\n{item['id']}", f"{_name(source_id, source)} · #{number}",
                         item.get("decision") == "accepted", "ok" if item.get("radiant_id") == 1 else "neutral",
                         _reason(item, found)))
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


class MeteorLists(QWidget):
    candidate_toggled = pyqtSignal(str, str, bool)
    frame_toggled = pyqtSignal(str, bool)
    retry_requested = pyqtSignal()

    def __init__(self):
        super().__init__()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.radiant_card, radiant = detail_group(tr("流星辐射点"))
        self.summary = label(role="caption", wrap=True)
        self.summary.setToolTip(tr("勾选决定哪些流星进入合成。未计入天顶引力与周日光行差（通常小于 1°）。"))
        radiant.addWidget(self.summary)
        self.candidates = CheckList(tr("流星候选"))
        radiant.addWidget(self.candidates)
        outer.addWidget(self.radiant_card)
        self.frames_card, frames = detail_group(tr("照片对齐"))
        self.frames = CheckList(tr("照片对齐"))
        frames.addWidget(self.frames)
        self.retry = QPushButton(tr("重试失败照片"))
        set_action_height(self.retry)
        frames.addWidget(self.retry)
        outer.addWidget(self.frames_card)
        self.candidates.toggled.connect(lambda key, checked: self.candidate_toggled.emit(*key.split("\n", 1), checked))
        self.frames.toggled.connect(self.frame_toggled)
        self.retry.clicked.connect(self.retry_requested)

    def refresh(self, selected, photos, radiant):
        """`selected` are the participating sources, `photos` every meteor source."""
        rows = candidate_rows(selected, radiant)
        self.candidates.set_rows(rows)
        self.candidates.setVisible(bool(rows))
        self.summary.setText(radiant_summary(radiant) if radiant else "")
        self.summary.setVisible(bool(radiant))
        self.radiant_card.setVisible(bool(rows or radiant))
        self.frames.set_rows(frame_rows(photos))
        self.frames_card.setVisible(bool(photos))
        self.retry.setVisible(any(_failed(source) for source in selected.values()))
