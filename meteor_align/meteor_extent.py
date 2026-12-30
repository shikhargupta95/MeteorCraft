"""The part of an automatic outline's trail that the blend should take from the original.

Detection works on a downscaled copy and leaves a narrow band, which cuts off a thinning tip and a
bright meteor's glow. Both are measured here on the full-resolution pixels when the blend is rendered;
the reviewed candidate itself (and so the radiant and the user's decisions) is not changed.
"""
from functools import lru_cache

import cv2
import numpy as np
from scipy.ndimage import binary_opening, maximum_filter1d, median_filter, uniform_filter1d
import tifffile

from .detail_cache import read_window
from .meteor_detect import covered_by_selection
from .project import signature

_ACROSS = 240  # px either side of the trail that is looked at
_MAX_GLOW = 180  # a fireball's glow passes 100 px; sky is measured beyond it
_PASSES = 8  # each follows a trail at most 0.6 of its length further
_FEATHER = 24
_KNOT = 24
_HALO_CORE = .4 * 65535  # only a near-saturating trail blooms; below this a wide excess is sky or land


class Outline(list):
    """An automatic outline; `trail`, if measured, says where the trail runs in it and how wide its glow is."""
    trail = None


def blend_outline(path, candidate):
    """The source polygon to blend for a candidate. Hand-drawn and edited outlines are used as they are."""
    if "outline" in candidate or str(candidate.get("id", "")).startswith("manual:"):
        return candidate.get("outline", candidate["source"])
    found = _measure(tuple(signature(path)), tuple(map(tuple, candidate["source"])))
    if found is None:
        return Outline(candidate["source"])
    polygon, shape = found
    outline = Outline(polygon)
    outline.trail = shape
    return outline


def blend_outlines(path, candidates):
    """One frame's outlines to blend, in order; None for one that a longer outline already takes in.

    Detection sometimes reports one trail twice. Extended, both cover all of it and its light would add twice.
    """
    outlines = [blend_outline(path, item) for item in candidates]
    automatic = [i for i, item in enumerate(candidates)
                 if "outline" not in item and not str(item.get("id", "")).startswith("manual:")]
    kept = []
    for i in sorted(automatic, key=lambda i: -cv2.contourArea(np.asarray(outlines[i], np.float32))):
        if any(covered_by_selection(outlines[i], outlines[j]) for j in kept):
            outlines[i] = None
        else:
            kept.append(i)
    return outlines


def _cross_sections(polygon, start, axis, normal, along):
    """The middle of the outline at each distance along its axis."""
    local = np.column_stack(((polygon - start) @ axis, (polygon - start) @ normal))
    after = np.roll(local, -1, axis=0)
    middle = []
    for t in along:
        crossing = (local[:, 0] - t) * (after[:, 0] - t) <= 0
        crossing &= local[:, 0] != after[:, 0]
        a, b = local[crossing], after[crossing]
        across = a[:, 1] + (t - a[:, 0]) / (b[:, 0] - a[:, 0]) * (b[:, 1] - a[:, 1])
        middle.append((across.min() + across.max()) / 2 if len(across) else 0.)
    return np.array(middle)


def _band(points, normal, halves):
    offset = halves * normal
    return np.concatenate((points - offset, (points + offset)[::-1]))


def _follow(path, size, polygon, half):
    """Fit the trail's line through an outline and see how far it carries on past both ends."""
    width, height = size
    centre = polygon.mean(axis=0)
    axis = np.linalg.svd(polygon - centre)[2][0]
    along = (polygon - centre) @ axis
    start = centre + along.min() * axis
    length = float(np.ptp(along))
    normal = np.array([-axis[1], axis[0]])
    reach = int(np.clip(.6 * length, 60, 400))
    t = np.arange(-reach, int(length) + reach + 1, dtype=float)

    inside = np.linspace(2, length - 2, max(3, int(length / _KNOT)))
    middle = _cross_sections(polygon, start, axis, normal, inside)

    ends = start + np.array([-reach, length + reach])[:, None] * axis
    low = np.maximum(np.floor(np.r_[ends, polygon].min(axis=0)).astype(int) - _ACROSS, 0)
    high = np.minimum(np.ceil(np.r_[ends, polygon].max(axis=0)).astype(int) + _ACROSS, [width, height])
    if (high - low < 2).any():
        return None
    pixels = read_window(path, (*low, *high))
    gray = pixels[..., :3].max(axis=2).astype(np.float32)
    if pixels.shape[2] == 4:
        gray[pixels[..., 3] == 0] = -1

    d = np.arange(-_ACROSS, _ACROSS + 1, dtype=float)

    def centreline(where, offsets):
        """Source points at `where` along the axis; `offsets` (at `inside`) continues straight past both ends."""
        across = np.interp(where, inside, offsets)
        span = min(len(inside), 6)
        for side, part in ((where < inside[0], slice(None, span)), (where > inside[-1], slice(-span, None))):
            slope, value = np.polyfit(inside[part], offsets[part], 1)
            across[side] = slope * where[side] + value
        return start + where[:, None] * axis + across[:, None] * normal

    def strip(offsets):
        points = (centreline(t, offsets) + d[:, None, None] * normal - low).astype(np.float32)
        return cv2.remap(gray, points[..., 0], points[..., 1], cv2.INTER_LINEAR,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=-1)

    # The band was fitted on the downscaled copy and can sit a few pixels off the trail: refit.
    rows = strip(middle)
    near = uniform_filter1d(rows[_ACROSS - 12:_ACROSS + 13], 15, axis=1)
    columns = np.clip(np.rint(inside).astype(int) + reach, 0, len(t) - 1)
    section = near[:, columns]
    peak = section.argmax(axis=0) - 12.
    weight = np.maximum(section.max(axis=0) - np.median(section, axis=0), 0)
    degree = 2 if length > 200 else 1
    if np.count_nonzero(weight) > degree + 2:
        for _ in range(3):
            fit = np.polyfit(inside, peak, degree, w=weight)
            weight[np.abs(np.polyval(fit, inside) - peak) > 3] = 0
            if np.count_nonzero(weight) <= degree + 2:
                break
        middle = middle + np.clip(np.polyval(fit, inside), -8, 8)
        rows = strip(middle)

    valid = rows >= 0

    def line(offset):
        """A thin line at `offset`, above the lines 13-16 px beside it."""
        at = _ACROSS + offset
        return rows[at - 1:at + 2].mean(axis=0) - np.median(rows[[at - 16, at - 13, at + 13, at + 16]], axis=0)

    controls = [line(offset) for offset in (-60, -44, 44, 60)]
    grain = 1.4826 * float(np.median(np.abs(controls))) + 1e-6

    def ridge(values):
        # A star is a short spike well above its surroundings; left in, it bridges the gap to a trail's end.
        typical = median_filter(values, 41)
        star = maximum_filter1d(values - typical > 6 * grain, 5)
        return uniform_filter1d(median_filter(np.where(star, 0, values), 21), 9)

    noise = 1.4826 * float(np.median(np.abs([ridge(values) for values in controls]))) + 1e-6
    present = (ridge(line(0)) > 3.5 * noise) & valid[_ACROSS - 16:_ACROSS + 17].all(axis=0)

    def extension(end, step):
        """How far the line continues past `end`, tolerating gaps of 12 px."""
        last, i, gap = end, end - 30 * step, 0
        while 0 <= i < len(t) and gap <= 12:
            if present[i]:
                last, gap = i, 0
            else:
                gap += 1
            i += step
        return max(0, (last - end) * step)

    first = reach
    final = reach + int(length)
    before, after = extension(first, -1), extension(final, 1)
    before, after = (value + 4 if value >= 6 else 0 for value in (before, after))
    return dict(start=start, axis=axis, normal=normal, length=length, reach=reach, rows=rows, before=before,
                after=after, line=lambda where: centreline(where, middle))


@lru_cache(maxsize=512)
def _measure(stamp, polygon):
    path = stamp[0]
    polygon = np.asarray(polygon, dtype=float)
    length = float(np.ptp((polygon - polygon.mean(axis=0)) @ np.linalg.svd(polygon - polygon.mean(axis=0))[2][0]))
    if length < 30:
        return None
    # Half-width of the reviewed band: its area over its length.
    half = float(np.clip(cv2.contourArea(polygon.astype(np.float32)) / (2 * length), 4, 20))
    with tifffile.TiffFile(path) as tif:
        height, width = tif.pages[0].shape[:2]
    # Detection may have found only part of a trail: follow it while the line goes on, never cut it where
    # it is still bright.
    reviewed = None  # both ends of the band detection found
    grown = False
    for _ in range(_PASSES):
        found = _follow(path, (width, height), polygon, half)
        if found is None:
            return None
        if reviewed is None:
            reviewed = found["start"] + np.outer([0, found["length"]], found["axis"])
        if max(found["before"], found["after"]) < _KNOT:
            break
        grown = True
        where = np.arange(-found["before"], found["length"] + found["after"] + _KNOT, _KNOT)
        where[-1] = found["length"] + found["after"]
        band = _band(found["line"](where), found["normal"], half)
        polygon = np.clip(band, 0, [width - 1, height - 1])
    start, axis, normal = found["start"], found["axis"], found["normal"]
    length, reach, rows = found["length"], found["reach"], found["rows"]
    before, after = found["before"], found["after"]
    d = np.arange(-_ACROSS, _ACROSS + 1, dtype=float)

    t0, t1 = -float(before), length + after
    knots = np.linspace(t0, t1, int(np.ceil((t1 - t0) / _KNOT)) + 1)

    # Glow: the across-trail profile of each stretch (a median along the trail drops the stars).
    widths = []
    near = far = 0.
    for knot in knots:
        column = int(round(knot)) + reach
        block = rows[:, max(0, column - 40):column + 41]
        profile = np.median(block, axis=1)
        profile[(block < 0).any(axis=1)] = np.nan
        outer = np.abs(d) > _ACROSS - 40
        usable = outer & np.isfinite(profile)
        core = profile[_ACROSS - 5:_ACROSS + 6].max() - np.median(profile[usable]) if usable.any() else 0
        if usable[d < 0].sum() < 20 or usable[d > 0].sum() < 20 or not core > _HALO_CORE:
            widths.append(0.)
            continue
        plane = np.polyfit(d[usable], profile[usable], 1)
        excess = uniform_filter1d(np.nan_to_num(profile - np.polyval(plane, d)), 9)
        scatter = 1.4826 * np.median(np.abs(excess[usable]))  # of the smoothed values the floor is compared with
        excess = np.minimum(excess[_ACROSS:], excess[_ACROSS::-1])  # a glow is on both sides; land or haze is not
        pixel = 1.4826 * np.median(np.abs(np.diff(block, axis=1))) / np.sqrt(2)
        floor = max(3 * scatter, .25 * pixel, 1e-6)
        below = np.flatnonzero(excess < floor)
        widths.append(min(float(below[0]) if below.size else _MAX_GLOW, _MAX_GLOW))
        if widths[-1]:
            near, far = near + excess[25:60].mean(), far + excess[40:90].mean()
    widths = np.array(widths)
    # A glow dims with distance. Light that stays level is sky beside land or haze, not the meteor's.
    if near <= 1.25 * far:
        widths[:] = 0
    if len(widths) > 3:
        widths = median_filter(widths, 3, mode="nearest")
        lit = binary_opening(widths > 0, np.ones(4))  # a glow runs for 100 px; less is a star or an edge
        widths = uniform_filter1d(widths * lit, 3, mode="nearest")
        # Fade a glow in and out over a few knots, with room for it while it fades.
        strength = uniform_filter1d(lit.astype(float), 5, mode="nearest")
        widths = maximum_filter1d(widths, 5) * (strength > 0)
    else:  # too short to carry a glow
        widths = strength = np.zeros(len(widths))
    if not (grown or before or after or widths.any()):
        return None

    points = found["line"](knots)
    halves = np.maximum(half, np.where(widths > 0, widths + _FEATHER, 0))
    band = _band(points, normal, halves[:, None])
    band = np.clip(band, 0, [width - 1, height - 1])
    shape = dict(start=start.tolist(), axis=axis.tolist(), half=half, reviewed=sorted(((reviewed - start) @ axis).tolist()), knots=knots.tolist(),
                 across=((points - start) @ normal).tolist(), widths=widths.tolist(), strength=strength.tolist())
    return band.tolist(), shape


def along_trail(excess, outline, ring, shape=None):
    """A per-pixel factor that keeps light carrying on along the trail and drops stars and grain beside it.

    excess: a source crop minus its sky plane; outline: the polygon in crop pixels; ring: (y, x) of the sky
    pixels outside it, which set how bright noise looks once averaged this way.
    """
    if shape is not None:
        axis = np.asarray(shape["axis"], dtype=float)
    else:
        axis = np.linalg.svd(outline - outline.mean(axis=0))[2][0]
    gray = excess.mean(axis=2)
    # Only the outline and the sky ring are looked at: a long diagonal trail fills little of its crop.
    near = np.zeros(gray.shape, np.uint8)
    cv2.fillPoly(near, [np.rint(outline).astype(np.int32)], 1)
    near = cv2.dilate(near, np.ones((11, 11), np.uint8))
    near[ring] = 1
    y, x = np.nonzero(near)
    wide = 4096  # OpenCV maps are limited to 32767 a side
    xs, ys = (np.resize(v.astype(np.float32), (-(-len(x) // wide), wide)) for v in (x, y))
    shifted = np.stack([cv2.remap(gray, xs - np.float32(k * axis[0]), ys - np.float32(k * axis[1]),
                                  cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE) for k in range(-24, 25, 3)])
    line = np.zeros_like(gray)
    # Medians behind, around and ahead: a star is too short for any of them, a trail's tip is not.
    line[y, x] = np.max([np.median(shifted[part], axis=0) for part in (slice(0, 9), slice(4, 13), slice(8, 17))],
                        axis=0).ravel()[:len(x)]

    def spread(values):
        middle = np.median(values)
        return middle, max(1e-6, 1.4826 * float(np.median(np.abs(values - middle))))

    middle, noise = spread(line[ring])
    line -= middle
    weight = np.clip((line - noise) / (2 * noise), 0, 1)
    weight = cv2.dilate(weight * weight * (3 - 2 * weight), np.ones((3, 3), np.uint8))
    # A star on the trail's wing carries on with the wing: beside the core, allow only what the line has
    # plus noise. The core (at least half the brightest line close by) is left alone, flares included.
    # The trail's own band: past it only the modelled glow is added.
    half = int(np.ceil(np.abs((outline - outline.mean(axis=0)) @ [-axis[1], axis[0]]).max()
                       if shape is None else shape["half"] + 6))
    core = line >= .5 * cv2.dilate(line, np.ones((2 * half + 1, 2 * half + 1), np.uint8))  # reaches the crest
    limit = np.maximum(line, 0) + spread(gray[ring])[1]
    return np.where(core, weight, weight * np.minimum(1, limit / np.maximum(gray, 1e-9)))[..., None]


def shape_trail(signal, excess, noise, shape, origin):
    """Keep the thinning ends, and outside the trail's own band only its glow, fading to nothing.

    signal: the trail signal of a source crop at `origin`; excess: the same before the noise floor.
    """
    height, width = signal.shape[:2]
    axis = np.asarray(shape["axis"], dtype=np.float32)
    x = np.arange(width, dtype=np.float32) + np.float32(origin[0] - shape["start"][0])
    y = (np.arange(height, dtype=np.float32) + np.float32(origin[1] - shape["start"][1]))[:, None]
    along = x * axis[0] + y * axis[1]
    across = -x * axis[1] + y * axis[0]
    across = np.abs(across - np.interp(along, shape["knots"], shape["across"]).astype(np.float32))

    # A tip near the noise is lost pixel by pixel under the noise floor. It is a line, so a median along
    # it (which also drops stars) still sees it; only the ends and only the line itself are lifted.
    first, last = shape["reviewed"]  # past these the trail is followed or thinning
    tip = (across <= 4) & ((along < first + 60) | (along > last - 60))
    if tip.any():
        line = np.median([cv2.warpAffine(excess, np.float32([[1, 0, -k * axis[0]], [0, 1, -k * axis[1]]]),
                                         (width, height), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                                         borderMode=cv2.BORDER_REPLICATE) for k in range(-12, 13, 3)], axis=0)
        signal = np.where(tip[..., None], np.maximum(signal, line - .4 * noise), signal)

    if not any(shape["widths"]):
        return signal.astype(np.float32)
    # The glow is modelled, not copied: at each stretch the median along the trail at every distance from it.
    # That has no stars and no grain, and reaches under the per-pixel noise floor of the signal.
    knots = np.asarray(shape["knots"])
    reach = int(max(shape["widths"])) + _FEATHER
    s = np.arange(knots[0] - 40, knots[-1] + 41, dtype=np.float32)
    d = np.arange(-reach, reach + 1, dtype=np.float32)
    middle = np.interp(s, knots, shape["across"]).astype(np.float32) + d[:, None]
    columns = shape["start"][0] - origin[0] + s * axis[0] - middle * axis[1]
    rows = shape["start"][1] - origin[1] + s * axis[1] + middle * axis[0]
    strip = cv2.remap(excess, columns.astype(np.float32), rows.astype(np.float32), cv2.INTER_LINEAR,
                      borderMode=cv2.BORDER_REPLICATE)
    table = np.zeros((len(knots), reach + 1, 3), np.float32)
    distance = np.arange(reach + 1, dtype=np.float32)
    for i, knot in enumerate(knots):
        if not shape["strength"][i]:
            continue
        column, edge = int(round(float(knot - s[0]))), int(shape["widths"][i])
        profile = np.median(strip[:, max(0, column - 40):column + 41], axis=1)
        left, right = profile[reach::-1], profile[reach:]
        # Local sky just past the glow, from both sides, so a gradient is not taken as light.
        a, b = np.median(left[edge:], axis=0), np.median(right[edge:], axis=0)
        slope = (b - a) / (edge + reach)
        left, right = left - (a + b) / 2 + slope * distance[:, None], right - (a + b) / 2 - slope * distance[:, None]
        # Both sides, and no more than the dimmer one allows: a land edge beside the trail is one-sided.
        value = np.minimum((left + right) / 2, np.minimum(left, right) + .2 * noise)
        fade = np.clip((edge + _FEATHER - distance) / _FEATHER, 0, 1)
        table[i] = np.maximum(uniform_filter1d(value, 3, axis=0), 0) * (
            shape["strength"][i] * fade * fade * (3 - 2 * fade))[:, None]
    position = np.interp(along, knots, np.arange(len(knots))).astype(np.float32)
    glow = cv2.remap(table, across.astype(np.float32), position, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    ends = np.clip(np.minimum(along - knots[0], knots[-1] - along) / 40, 0, 1)
    glow *= (ends * ends * (3 - 2 * ends))[..., None]
    outer = np.clip((across - shape["half"]) / 6, 0, 1)[..., None]
    return np.maximum(signal * (1 - outer), glow).astype(np.float32)
