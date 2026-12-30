"""Candidates that are not meteors: smeared stars, satellites and aircraft.

`inspect` reads the pixels of one trail once, at detection. `moving_objects` compares trails of
different frames on the sky. Both are conservative: a meteor wrongly left in the list costs one
untick, a meteor wrongly taken out may never be seen.
"""
import cv2
import numpy as np

# Pixel thresholds were measured on 20 mm, 24 MP frames. Trail lengths are counted in neighbouring star
# images: smears are at most 25 of them, the shortest real trail seen was 21.7.


def _ends(polygon):
    from .meteor_radiant import endpoints
    return endpoints(polygon)


def _profile(gray, start, direction, length):
    """Along the trail: background-free peak brightness, where across it the peak lies, and the noise."""
    normal = np.array([-direction[1], direction[0]])
    along = start + np.arange(0, length + 1)[:, None] * direction

    def sample(offsets):
        points = (along + offsets[:, None, None] * normal).astype(np.float32)
        return cv2.remap(gray, points[..., 0], points[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    offsets = np.arange(-8., 9.)
    flank = sample(np.r_[np.arange(-24., -12), np.arange(13., 25)])
    background = np.median(flank)
    noise = 1.4826 * np.median(np.abs(flank - background)) + 1
    core = cv2.GaussianBlur(sample(offsets), (0, 0), 1) - background
    return core.max(axis=0), offsets[core.argmax(axis=0)], noise


def _star_length(gray, outline):
    """Median long axis of the star images around the outline, or None when there are too few."""
    residual = gray - cv2.GaussianBlur(gray, (0, 0), 10)
    noise = 1.4826 * np.median(np.abs(residual - np.median(residual))) + 1
    trail = cv2.fillPoly(np.zeros(gray.shape, np.uint8), [np.rint(outline).astype(np.int32)], 1)
    trail = cv2.dilate(trail, np.ones((15, 15), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats((residual > 6 * noise).astype(np.uint8))
    lengths = []
    for index in range(1, count):
        x, y, width, height, area = stats[index]
        if not 6 <= area <= 600:
            continue
        rows, columns = np.nonzero(labels[y:y + height, x:x + width] == index)
        if trail[rows + y, columns + x].any():
            continue
        variance = np.linalg.eigvalsh(np.cov(np.c_[columns, rows].T) + np.eye(2) / 12)[1]
        lengths.append(np.sqrt(12 * variance))
    return float(np.median(lengths)) if len(lengths) >= 5 else None


def _fragments(peak, across, noise):
    """How much a trail is separate blobs rather than one line: the share of it in deep valleys, and how
    far (px) its light lies off a smooth path."""
    light = np.maximum(peak, 0)
    left = np.array([light[max(0, i - 20):i + 1].max() for i in range(len(light))])
    right = np.array([light[i:i + 21].max() for i in range(len(light))])
    valleys = float(np.mean(light < .5 * np.maximum(np.minimum(left, right), 1)))
    bright = np.flatnonzero(peak > np.maximum(3 * noise, .5 * np.median(peak)))
    if len(bright) <= 5:
        return valleys, 0.
    path = np.polyfit(bright, across[bright], 2 if len(peak) > 60 else 1)
    return valleys, float(np.mean(np.abs(across[bright] - np.polyval(path, bright))))


def _smeared(length, star, valleys, scatter):
    """A short trail breaks into blobs one way or the other; a longer one must do both, clearly."""
    stars = length / star
    return (stars < 16 and (valleys >= .1 or scatter >= 1.2)) or (stars < 40 and valleys >= .25 and scatter >= 1.2)


def _blinks(peak, noise):
    """Four or more evenly spaced flashes well above the trail's own light: an aircraft's strobe."""
    median = max(float(np.median(peak)), 0.)
    flash = peak > max(2 * median, median + 6 * noise)
    edges = np.flatnonzero(np.diff(np.r_[False, flash, False]))
    centres = (edges[::2] + edges[1::2]) / 2
    if len(centres) < 4:
        return False
    gaps = np.diff(centres)
    return bool(gaps.mean() >= 12 and gaps.std() <= .2 * gaps.mean())


def inspect(raw, polygon):
    """{"smear", "blinks"} for one outline on the source pixels (H, W, 3 or 4)."""
    outline = np.asarray(polygon, dtype=float)
    first, last = _ends(outline)
    length = float(np.linalg.norm(last - first))
    if not length >= 1:
        return dict(smear=False, blinks=False)
    low = np.maximum(outline.min(axis=0).astype(int) - 220, 0)
    high = np.minimum(outline.max(axis=0).astype(int) + 220, raw.shape[1::-1])
    if (high - low < 2).any():  # an outline outside the pixels says nothing
        return dict(smear=False, blinks=False)
    gray = np.asarray(raw[low[1]:high[1], low[0]:high[0], :3]).max(axis=2).astype(np.float32)
    peak, across, noise = _profile(gray, first - low, (last - first) / length, length)
    valleys, scatter = _fragments(peak, across, noise)
    smear = False
    if valleys >= .1 or scatter >= 1.2:  # measuring the stars is the slow part
        star = _star_length(gray, outline - low)
        smear = star is not None and _smeared(length, star, valleys, scatter)
    return dict(smear=smear, blinks=not smear and _blinks(peak, noise))


def _angle(a, b):
    return np.arctan2(np.linalg.norm(np.cross(a, b)), np.dot(a, b))


def moving_objects(trails, *, window=80.):
    """Ids of trails that are one object still moving in another frame: a satellite or an aircraft.

    trails: [{id, start, end (ICRS unit rays), time (s), exposure (s)}]. Such an object keeps its speed,
    so a second frame `dt` later shows it on the same great circle, about as long, and
    length / exposure * dt further on. A meteor is gone within a second and does none of that.

    Two meteors of one shower can share a great circle too, so it must match closely: the one real moving
    track measured was within 0.13 deg, two Geminids that passed every other test 0.97 deg.
    """
    rows = []
    for trail in trails:
        if trail.get("time") is None or not trail.get("exposure"):
            continue
        start, end = np.asarray(trail["start"]), np.asarray(trail["end"])
        normal = np.cross(start, end)
        rows.append((trail["id"], trail["time"], trail["exposure"], start, end,
                     normal / np.linalg.norm(normal), _angle(start, end), (start + end) / np.linalg.norm(start + end)))
    rows.sort(key=lambda row: row[1])
    found, steps = set(), {}  # steps: {id: [(later id, speed, moved from, to)]}
    for index, (key, time, exposure, start, end, normal, length, middle) in enumerate(rows):
        for other, later, _, first, last, plane, size, centre in rows[index + 1:]:
            gap = later - time
            if gap > window:
                break
            if gap <= 0 or not .7 <= size / length <= 1.45:
                continue
            off = max(abs(normal @ first), abs(normal @ last), abs(plane @ start), abs(plane @ end))
            expected = (length + size) / 2 / exposure * gap
            if off > np.sin(np.deg2rad(.4)):
                continue
            ratio = _angle(middle, centre) / expected
            if abs(ratio - 1) <= .2:
                found.update((key, other))
            # An outline pads a short streak, so it moves less than its length says. Accept that only
            # when a third frame shows the same speed in the same direction.
            if .5 <= ratio <= 1.25:
                steps.setdefault(key, []).append((other, _angle(middle, centre) / gap, centre - middle))
    for key, links in steps.items():
        for other, speed, motion in links:
            for third, again, onward in steps.get(other, ()):
                if abs(again / speed - 1) <= .1 and motion @ onward > 0:
                    found.update((key, other, third))
    return found
