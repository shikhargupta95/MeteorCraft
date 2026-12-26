"""Meteor page card: every radiant of the night, ticked to select its members."""
from PyQt5.QtCore import pyqtSignal
from PyQt5.QtWidgets import QVBoxLayout, QWidget

from meteor_align import showers
from meteor_align.i18n import tr
from .checklist import CheckList
from .materials import detail_group
from .widgets import label


def radiant_rows(radiant):
    rows = []
    for index, row in enumerate((radiant or {}).get("radiants") or ()):
        name = showers.label(row["shower"]) if row.get("shower") else tr("辐射点 {number}", number=index + 1)
        if index == 0 and radiant.get("user"):
            name = tr("{name}（手动设置）", name=name)
        text = tr("{name} · {count} 条 · 赤经 {ra:.1f}° 赤纬 {dec:+.1f}°", name=name, count=row["inliers"],
                  ra=row["ra_deg"], dec=row["dec_deg"])
        tip = text
        if "p99" in row:
            tip += "\n" + tr("相符轨迹 {count} 条 · 随机轨迹第 99 百分位 {p99:.0f}", count=row["observed"], p99=row["p99"])
        rows.append((str(index), text, row["ticked"], "ok" if row["ticked"] else "neutral", tip))
    return rows


class RadiantList(QWidget):
    toggled = pyqtSignal(int, bool)

    def __init__(self):
        super().__init__()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        card, box = detail_group(tr("辐射点列表"))
        box.addWidget(label(tr("勾选辐射点即选中其成员；逐颗手动勾选的流星保持不变。"), "caption", wrap=True))
        self.list = CheckList(tr("辐射点列表"))
        box.addWidget(self.list)
        outer.addWidget(card)
        self.list.toggled.connect(lambda key, checked: self.toggled.emit(int(key), checked))

    def refresh(self, radiant):
        rows = radiant_rows(radiant)
        self.list.set_rows(rows)
        self.setVisible(bool(rows))
