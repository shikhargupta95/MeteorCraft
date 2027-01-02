"""Which kept meteor is under the cursor on the composite preview."""
from pathlib import PureWindowsPath

import cv2
import numpy as np

from meteor_align.i18n import tr
from meteor_align.stitch_meteor_layer import projected_outlines, resized_model


def radiant_label(candidate, radiant):
    """The member's shower when its radiant has a name, otherwise the radiant membership."""
    radiant = radiant or {}
    number = candidate.get("radiant_id")  # 1-based into radiant["radiants"], where the solver lists several
    rows = radiant.get("radiants") or ()
    code = rows[number - 1].get("shower") if number and number <= len(rows) else None
    if code:
        try:
            from meteor_align.showers import label
        except ImportError:
            return code
        return label(code)
    if number == 1:
        return tr("辐射点成员")
    if number:
        return tr("辐射点 {number} 成员", number=number)
    if radiant.get("found") and candidate.get("radiant_distance_deg") is not None:
        return tr("偶现流星")
    return ""


def shown_meteors(sources, radiant, hidden=()):
    """The meteors drawn on the composite: kept ones, minus `hidden` ("source · candidate", as the render reports)."""
    rows = []
    for source_id, source in sources.items():
        candidates = (source.get("stitch_alignment") or {}).get("candidates") or ()
        for number, item in enumerate(candidates, 1):
            if item.get("decision") != "accepted" or f"{source_id} · {item['id']}" in hidden:
                continue
            name = PureWindowsPath(source.get("path", "")).name or source_id
            text = " · ".join(filter(None, (name, f"#{number}", radiant_label(item, radiant))))
            rows.append((source_id, item["id"], text))
    return rows


def hover_targets(sources, rows, size):
    """[(source_id, candidate_id, label, outlines)] in pixels of the `size` base, computed once per preview."""
    targets = []
    for source_id, candidate_id, text in rows:
        try:
            model = sources[source_id]["stitch_alignment"]
            item = next(c for c in model["candidates"] if c["id"] == candidate_id)
            if list(model["chart"]["size"]) != list(size):
                model = resized_model(model, size)
            outlines = [np.float32(o) for o in
                        projected_outlines(item.get("outline", item["source"]), model, size)]
        except (KeyError, TypeError, ValueError, StopIteration):
            continue  # a record without usable geometry is simply not hoverable
        targets.append((source_id, candidate_id, text, outlines))
    return targets


def hits(targets, point, reach):
    """Every target with an outline within `reach` pixels of `point`: trails are only a few pixels wide."""
    x, y = point
    found = []
    for target in targets:
        for outline in target[3]:
            low, high = outline.min(axis=0), outline.max(axis=0)
            if (low[0] - reach <= x <= high[0] + reach and low[1] - reach <= y <= high[1] + reach
                    and cv2.pointPolygonTest(outline, (float(x), float(y)), True) >= -reach):
                found.append(target)
                break
    return found
