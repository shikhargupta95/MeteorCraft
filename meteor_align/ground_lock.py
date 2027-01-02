"""Put the ground back together in a stitch that was solved on the stars.

Photos taken over many minutes line up on the stars, so the ground drifts by the sky's rotation.
Turning each camera back by that rotation, about one axis found from the ground itself, and blending
those poses gives a second panorama whose ground matches. Only its ground is laid over the normal one.
"""
import logging
import re
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import tifffile

from . import fast_geometry
from .i18n import tr

_RATE = 2 * np.pi / 86164.1  # sidereal rotation, radians per second
_GRID = (1500, 750)  # equirectangular search grid
_MIN_GAIN = .1  # the ground must match this much better turned than as solved


def capture_seconds(paths):
    """Seconds from the middle exposure for each photo, or None when the camera times are missing."""
    times = []
    for path in paths:
        try:
            with tifffile.TiffFile(path) as tif:
                exif = tif.pages[0].tags.get('ExifTag')
                stamp = exif.value['DateTimeOriginal']
            times.append(datetime.strptime(str(stamp).strip('\0 '), '%Y:%m:%d %H:%M:%S').timestamp())
        except (AttributeError, KeyError, TypeError, ValueError, OSError):
            return None
    times = np.array(times)
    return None if np.ptp(times) == 0 else times - np.median(times)


def _source_masks(paths):
    """Per photo: 320x320 ground mask and (width, height)."""
    from .sky_segment import segment_probability
    result = []
    for path in paths:
        probability = segment_probability(path)
        if probability is None:
            raise ValueError(tr('天空识别模型缺失。'))
        with tifffile.TiffFile(path) as tif:
            height, width = tif.pages[0].shape[:2]
        result.append((probability < .5, (width, height)))
    return result


def _on_ground(mask, size, points):
    """True for source pixel positions that are inside the photo and on the ground."""
    inside = np.isfinite(points).all(1) & (points >= 0).all(1) & (points[:, 0] < size[0]) & (points[:, 1] < size[1])
    out = np.zeros(len(points), bool)
    cell = (points[inside] / size * 320).astype(int).clip(0, 319)
    out[inside] = mask[cell[:, 1], cell[:, 0]]
    return out


def _poses(pto):
    rows = [row for row in Path(pto).read_text('utf-8', 'surrogateescape').splitlines() if row.startswith('i ')]
    return fast_geometry._rotations(np.radians([[fast_geometry._value(row, key) for key in 'ypr'] for row in rows]))


def _ground_share(pto, masks):
    """Share of the matching points that lie on the ground."""
    hits = total = 0
    for row in Path(pto).read_text('utf-8', 'surrogateescape').splitlines():
        if row.startswith('c '):
            values = dict(re.findall(r' ([nxy])(-?[\d.]+)', row))
            mask, size = masks[int(values['n'])]
            hits += bool(_on_ground(mask, size, np.array([[float(values['x']), float(values['y'])]]))[0])
            total += 1
    return hits / total if total else 0.


def _turn(axis, angle):
    cross = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


# Directions use fast_geometry's frame: x right, y down, z forward.
def _directions(x, y, width, height):
    lon, lat = (x / width - .5) * 2 * np.pi, (.5 - y / height) * np.pi
    return np.stack([np.cos(lat) * np.sin(lon), -np.sin(lat), np.cos(lat) * np.cos(lon)], -1)


def _grid_positions(directions, width, height):
    lon = np.arctan2(directions[..., 0], directions[..., 2])
    lat = np.arcsin(np.clip(-directions[..., 1], -1, 1))
    x = ((lon / (2 * np.pi) + .5) * width).astype(int) % width
    y = ((.5 - lat / np.pi) * height).astype(int).clip(0, height - 1)
    return x, y


def _views(native, solved, paths, masks):
    """Ground detail and ground mask of each photo on the search grid."""
    width, height = _GRID
    equi = native.modify('ground-grid', solved, '--projection=2', '--fov=360x180',
                         f'--canvas={width}x{height}', f'--crop=0,{width},0,{height}')
    rays = _directions(*np.meshgrid(np.arange(width) + .5, np.arange(height) + .5), width, height)
    views = []
    for index, (path, turn) in enumerate(zip(paths, _poses(solved))):
        _check(native)
        mask, size = masks[index]
        detail, ground = np.zeros((height, width), np.float32), np.zeros((height, width), bool)
        ys, xs = np.nonzero(rays @ turn[:, 2] > .3)  # within 72 degrees of where the camera points
        points = native.transform(equi, np.c_[np.full(len(xs), index), xs, ys], inverse=True)
        on = _on_ground(mask, size, points)
        if on.sum() > 500:
            with tifffile.TiffFile(path) as tif:
                image = tif.pages[0].asarray()[..., :3]
            scale = 400 / max(size)
            gray = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA).astype(np.float32)
            gray = gray.mean(2) * (255 / np.iinfo(image.dtype).max)
            cell = (points[on] * scale).astype(int)
            plane = np.zeros((height, width), np.float32)
            plane[ys[on], xs[on]] = gray[cell[:, 1].clip(0, gray.shape[0] - 1), cell[:, 0].clip(0, gray.shape[1] - 1)]
            ground[ys[on], xs[on]] = True
            # Local contrast only, so exposure differences and sky glow do not count.
            high = plane - cv2.GaussianBlur(plane, (0, 0), 6)
            detail = high / (np.sqrt(cv2.GaussianBlur(high * high, (0, 0), 8)) + 1.5)
        views.append((detail, ground))
    return views, rays


def _check(native):
    if native.cancelled():
        raise InterruptedError(tr('全景拼接已取消'))


def _find_axis(native, views, rays, seconds):
    """Return (score as solved, best score, best axis)."""
    width, height = _GRID
    rng = np.random.default_rng(0)
    samples = {}
    for index, (detail, ground) in enumerate(views):
        inner = cv2.erode(ground.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        ys, xs = np.nonzero(inner)
        if len(ys) > 500:
            pick = rng.choice(len(ys), min(len(ys), 1500), replace=False)
            samples[index] = (rays[ys[pick], xs[pick]], detail[ys[pick], xs[pick]])
    overlap = {(i, j): int((views[i][1] & views[j][1]).sum()) for i in samples for j in samples if i < j}
    pairs = sorted((pair for pair, count in overlap.items() if count > 300), key=overlap.get, reverse=True)[:40]
    if not pairs:
        return 0., 0., None
    floor = sum(len(samples[i][1]) for i, _ in pairs) * .25  # losing overlap must not look like improving

    def score(axis, still=False):
        total = weight = 0.
        for i, j in pairs:
            directions, values = samples[i]
            relative = np.eye(3) if still else _turn(axis, _RATE * seconds[j]).T @ _turn(axis, _RATE * seconds[i])
            x, y = _grid_positions(directions @ relative.T, width, height)
            ok = views[j][1][y, x]
            if ok.sum() < 100:
                continue
            a, b = values[ok] - values[ok].mean(), views[j][0][y[ok], x[ok]]
            b = b - b.mean()
            total += float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-6)) * ok.sum()
            weight += ok.sum()
        return total / max(weight, floor)

    def unit(lat, lon):
        return _directions((lon / 360 + .5) * width, (.5 - lat / 180) * height, width, height)

    found = []
    for lat in np.arange(-90, 90.1, 6):
        _check(native)
        for lon in np.arange(-180, 180, 6 / max(np.cos(np.radians(lat)), 6 / 360)):
            found.append((score(unit(lat, lon)), float(lat), float(lon)))
    found.sort(reverse=True)
    for step in (3., 1.5, .7, .3):
        _check(native)
        for _, lat, lon in found[:3]:
            for a in (-step, 0, step):
                for b in (-step, 0, step):
                    la, lo = lat + a, lon + b / max(np.cos(np.radians(lat)), .1)
                    found.append((score(unit(la, lo)), la, lo))
        found = sorted(set(found), reverse=True)[:6]
    best, lat, lon = found[0]
    return score(unit(0, 0), still=True), best, unit(lat, lon)


def measure(native, solved, paths):
    """Return (ground record or None, status). The record survives re-projection and rotation of the solve."""
    seconds = capture_seconds(paths)
    if seconds is None:
        return None, 'no_times'
    log = logging.getLogger(__name__)
    masks = _source_masks(paths)
    share = _ground_share(solved, masks)
    if share > .5:
        log.info('ground lock: not needed, %.0f%% of matching points are on the ground', 100 * share)
        return None, 'not_needed'
    views, rays = _views(native, solved, paths, masks)
    still, turned, axis = _find_axis(native, views, rays, seconds)
    log.info('ground lock: ground match %.3f as solved, %.3f turned', still, turned)
    if axis is None or turned < still + _MIN_GAIN:
        return None, 'not_needed'
    # Held in the first camera's own coordinates, so rotating the whole panorama does not disturb it.
    return dict(axis=(_poses(solved)[0].T @ axis).tolist(), angles=(_RATE * seconds).tolist()), 'applied'


def turned_project(source, destination, ground):
    """Copy a PTO with each camera turned back by the sky's motion since the middle exposure."""
    poses = _poses(source)
    if len(poses) != len(ground['angles']):
        raise ValueError(tr('全景构图数据无效，请重新生成预览。'))
    axis = poses[0] @ np.array(ground['axis'])
    rows = Path(source).read_bytes().split(b'\n')
    number = 0
    for at, row in enumerate(rows):
        if not row.startswith(b'i '):
            continue
        turn = _turn(axis / np.linalg.norm(axis), ground['angles'][number]) @ poses[number]
        values = dict(y=np.arctan2(turn[0, 2], turn[2, 2]), p=np.arcsin(np.clip(-turn[1, 2], -1, 1)),
                      r=np.arctan2(turn[1, 0], turn[1, 1]))
        for key, value in values.items():
            row, count = re.subn(rb' %s-?[\d.eE+-]+(?= |$|\r)' % key.encode(),
                                 b' %s%.10f' % (key.encode(), np.degrees(value)), row, count=1)
            if count != 1:
                raise ValueError(tr('全景构图数据无效，请重新生成预览。'))
        rows[at] = row
        number += 1
    destination.write_bytes(b'\n'.join(rows))
    return destination


def composite(native, ground_native, layout, turned, paths, layers, turned_layers, output, turned_output, origin):
    """Lay the ground of `turned_output` over `output`, filling what the moved skyline uncovers with sky."""
    from .desktop_stitch import _position
    masks = _source_masks(paths)
    with tifffile.TiffFile(output) as tif:
        page = tif.pages[0]
        base = page.asarray()
        profile = page.tags[34675].value if 34675 in page.tags else None
    with tifffile.TiffFile(turned_output) as tif:
        over = tif.pages[0].asarray()
    height, width = base.shape[:2]
    step = max(2, round(width / 1500))
    small = (len(range(0, height, step)), len(range(0, width, step)))
    x0, y0 = origin

    def coarse(layer_list, pto, work, sky):
        """Union of each layer's ground (or sky) pixels on the coarse grid, plus the per-layer masks."""
        union, each = np.zeros(small, bool), []
        for index, layer in enumerate(layer_list):
            _check(native)
            with tifffile.TiffFile(layer) as tif:
                page = tif.pages[0]
                left, top = _position(page, 'X'), _position(page, 'Y')
                alpha = page.asarray()[..., 3] > 0
            ys, xs = np.mgrid[0:small[0], 0:small[1]] * step
            ly, lx = ys + y0 - top, xs + x0 - left
            inside = (ly >= 0) & (lx >= 0) & (ly < alpha.shape[0]) & (lx < alpha.shape[1])
            inside[inside] = alpha[ly[inside], lx[inside]]
            mask, size = masks[index]
            rows, cols = np.nonzero(inside)
            here = np.zeros(small, bool)
            if len(rows):
                points = work.transform(
                    pto, np.c_[np.full(len(rows), index), xs[rows, cols] + x0, ys[rows, cols] + y0], inverse=True)
                on = _on_ground(mask, size, points)
                here[rows, cols] = ~on if sky else on
            union |= here
            each.append((here, left, top))
        return union, each

    old, _ = coarse(layers, layout.pto, native, False)
    new, _ = coarse(turned_layers, turned, ground_native, False)
    _, sky = coarse(layers, layout.pto, native, True)
    # Degrees to coarse cells, so preview and export cut the same strip of sky.
    per_degree = width / max(_field_of(layout.pto), 1) / step
    round_kernel = lambda degrees: cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * max(1, round(degrees * per_degree)) + 1,) * 2)
    blur = lambda mask, degrees: cv2.GaussianBlur(mask.astype(np.float32), (0, 0), max(.6, degrees * per_degree))
    ground = cv2.dilate(new.astype(np.uint8), round_kernel(.4))
    weight = blur(ground, .2)
    # Wider than the ground's own margin: smeared skylines leave ghosts well above the sky mask's edge.
    gone = cv2.dilate(old.astype(np.uint8), round_kernel(1.)) & (1 - ground)
    fill_weight = blur(gone, .25)

    def full(plane, top, bottom):
        """Rows top:bottom of a coarse plane at output size."""
        ys = (np.arange(top, bottom, dtype=np.float32) / step)
        xs = (np.arange(width, dtype=np.float32) / step)
        mapx, mapy = np.meshgrid(xs, ys.astype(np.float32))
        return cv2.remap(plane, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    rows = np.flatnonzero((fill_weight > .002).any(1))
    if len(rows):
        top, bottom = int(rows[0]) * step, min(height, int(rows[-1] + 1) * step)
        total = np.zeros((bottom - top, width, 3), np.float32)
        count = np.zeros((bottom - top, width), np.float32)
        for (here, left, layer_top), layer in zip(sky, layers):
            _check(native)
            with tifffile.TiffFile(layer) as tif:
                pixels = tif.pages[0].asarray()
            a, b = max(top, layer_top - y0), min(bottom, layer_top - y0 + pixels.shape[0])
            c, d = max(0, left - x0), min(width, left - x0 + pixels.shape[1])
            if a >= b or c >= d:
                continue
            part = pixels[a + y0 - layer_top:b + y0 - layer_top, c + x0 - left:d + x0 - left]
            share = full(here.astype(np.float32), a, b)[:, c:d] * (part[..., 3] > 0)
            total[a - top:b - top, c:d] += part[..., :3] * share[..., None]
            count[a - top:b - top, c:d] += share
        u = full(fill_weight, top, bottom) * (count > .02) * (base[top:bottom, :, 3] > 0)
        view = base[top:bottom, :, :3]
        view[:] = np.rint(view * (1 - u[..., None]) + total / np.maximum(count, 1e-6)[..., None] * u[..., None])
    for top in range(0, height, 256):
        bottom = min(height, top + 256)
        m = full(weight, top, bottom) * (over[top:bottom, :, 3] > 0) * (base[top:bottom, :, 3] > 0)
        view = base[top:bottom, :, :3]
        view[:] = np.rint(view * (1 - m[..., None]) + over[top:bottom, :, :3] * m[..., None])
    tifffile.imwrite(output, base, photometric='rgb', extrasamples='unassalpha', iccprofile=profile,
                     compression='lzw', resolution=(300, 300), metadata=None)


def _field_of(pto):
    line = next(row for row in Path(pto).read_bytes().splitlines() if row.startswith(b'p '))
    return float(re.search(rb' v([\d.]+)', line)[1])
