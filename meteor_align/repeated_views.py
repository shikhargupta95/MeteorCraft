"""Stop early when a panorama set is mostly the same few views: Enblend cannot seam it, hours later."""
import re
from pathlib import Path

import numpy as np

from . import fast_geometry
from .i18n import tr

# Turned less than this share of the field of view, two photos are the same view (over 90% overlap).
_SAME_VIEW = .1
# shortcut: a set shot twice per view carries on as before; only clear repetition stops it.
_PHOTOS_PER_VIEW = 3


class RepeatedViews(ValueError):
    """The full Hugin assistant cannot help with this, so it must not be tried."""


def views(pto):
    """Group photo numbers that show the same view in a solved project."""
    rows = [row for row in Path(pto).read_text('utf-8', 'surrogateescape').splitlines() if row.startswith('i ')]
    turns = fast_geometry._rotations(np.radians(
        [[fast_geometry._value(row, key) for key in 'ypr'] for row in rows]))
    # The narrowest lens in the set: a stitched panorama left among the frames must not set the yardstick.
    # Linked values (v=1) repeat another row and are skipped.
    field = min(float(value) for row in rows for value in re.findall(r' v([\d.]+)', row))
    limit = np.cos(np.radians(_SAME_VIEW * field))
    groups = []
    for number, turn in enumerate(turns):
        for group in groups:
            if (np.trace(turns[group[0]].T @ turn) - 1) / 2 >= limit:
                group.append(number)
                break
        else:
            groups.append([number])
    return groups


def check(pto, paths):
    groups = views(pto)
    if len(groups) < 2 or len(paths) < _PHOTOS_PER_VIEW * len(groups):
        return
    # The middle photo of each group, by the name the user knows (without the developed-raw suffix).
    keep = [re.sub(r'-[0-9a-f]{8}(-shadow)?$', '', Path(paths[group[len(group) // 2]]).stem)
            for group in groups]
    names = ', '.join(keep[:20]) + (' …' if len(keep) > 20 else '')
    raise RepeatedViews(tr("{count} 张照片只拍到 {views} 个不同画面，重复的照片选不出接缝。请每个画面只保留一张后重试，例如：{names}",
                           count=len(paths), views=len(groups), names=names))
