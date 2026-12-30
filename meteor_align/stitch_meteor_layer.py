"""Source-bound meteor layers for the adopted panorama."""
from .i18n import tr
from copy import deepcopy
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
from PIL import ImageCms
import tifffile

from .detail_cache import read_window
from .display_color import display_pixels, is_linear_srgb, tiff_color_options
from .image_input import associated_alpha, normalize
from .meteor_background import linear_to_srgb, srgb_to_linear
from .meteor_extent import Outline, along_trail, blend_outline, blend_outlines, shape_trail
from .performance import ordered_map
from .panorama_encoding import _convert_rgb, _profile
from .project import binding, signature
from . import export_names, target_sky
from .stitch_meteor import base_identity, check, current_alignment, forward, geometry, is_base_frame
from .stitch_stars import camera_rays


@lru_cache(maxsize=1)
def _srgb_profile():
    return ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


def meteor_profile(page, external):
    """Return the source color identifier and the transfer used by the signal compositor."""
    if not external:
        profile, name = _profile(page)
        return profile, name == "Adobe RGB (1998)"
    tag = page.tags.get(34675)
    if tag is None:
        profile = "linear_srgb" if is_linear_srgb(page) else None
        return profile, profile or False
    try:
        profile = ImageCms.ImageCmsProfile(BytesIO(tag.value))
        if profile.profile.xcolor_space.strip() != "RGB":
            raise ValueError()
        name = ImageCms.getProfileDescription(profile).strip()
    except (OSError, TypeError, ValueError, ImageCms.PyCMSError) as error:
        raise ValueError(tr("TIFF 中的 RGB ICC 配置文件无法读取。")) from error
    if name in ("sRGB built-in", "sRGB IEC61966-2.1", "Adobe RGB (1998)"):
        return tag.value, name == "Adobe RGB (1998)"
    return tag.value, tag.value


def _convert_samples(pixels, source, target):
    if source == target:
        return pixels
    if source == "linear_srgb":
        pixels = _encoded(pixels.astype(np.float32)/65535, False)
        source = None
    linear = target == "linear_srgb"
    target = None if linear else target
    if source != target:
        pixels = _convert_rgb(pixels, source or _srgb_profile(), target or _srgb_profile())
    return np.rint(_linear(pixels, False)*65535).astype(np.uint16) if linear else pixels


def _linear(rgb, transfer):
    if isinstance(transfer, bytes):
        # A masked selection is Nx3. LittleCMS expects image dimensions.
        rgb = _convert_rgb(rgb.reshape(1, -1, 3), transfer, _srgb_profile()).reshape(rgb.shape)
    values = rgb.astype(np.float32) / 65535
    if transfer == "linear_srgb":
        return values
    return values ** (563 / 256) if transfer is True else srgb_to_linear(values)


def _encoded(rgb, transfer):
    values = np.clip(rgb, 0, 1)
    if transfer != "linear_srgb":
        values = values ** (256 / 563) if transfer is True else linear_to_srgb(values)
    rgb = np.rint(values * 65535).astype(np.uint16)
    if isinstance(transfer, bytes):
        return _convert_rgb(rgb.reshape(1, -1, 3), _srgb_profile(), transfer).reshape(rgb.shape)
    return rgb


def display_meteor_pixels(output, profile, transfer):
    if isinstance(transfer, bytes):
        output = output.copy()
        output[..., :3] = _convert_rgb(output[..., :3], profile, _srgb_profile())
        return display_pixels(output, False)
    linear = transfer == "linear_srgb"
    return display_pixels(output, linear, None if linear else profile)


def resized_model(original, size):
    from .desktop_framing import resize_chart
    model = deepcopy(original)
    chart = model["chart"]
    model["chart"] = resize_chart(chart, size)
    k = size[0]/chart["size"][0]
    if "correction" in model:
        model["correction"] = (np.asarray(model["correction"])*k).tolist()
    for window in model.get("local", ()):  # chart pixels scale linearly, and so do the displacements
        window.update(centre=(np.asarray(window["centre"])*k).tolist(), scale=window["scale"]*k,
                      delta=(np.asarray(window["delta"])*k).tolist())
    return model


def _sky_signal(pixels, polygon, adobe, shape=None, origin=(0, 0), automatic=False):
    """Estimate the local sky in linear RGB from a band outside the reviewed outline."""
    mask = np.zeros(pixels.shape[:2], np.uint8)
    cv2.fillPoly(mask, [np.rint(polygon * 256).astype(np.int32)], 1, shift=8)
    radius = 12
    ring = (cv2.dilate(mask, np.ones((2*radius+1, 2*radius+1), np.uint8)) >
            cv2.dilate(mask, np.ones((7, 7), np.uint8)))
    coverage = None
    if pixels.shape[-1] == 4:
        coverage = pixels[..., 3].astype(np.float32) / 65535
        ring &= coverage > 0
    y, x = np.nonzero(ring)
    if len(x) < 40:
        raise ValueError(tr("选区外缺少可测量的天空，请调整边界。"))
    rgb = _linear(pixels[..., :3], adobe)
    step = max(1, len(x) // 6000)
    x, y = x[::step], y[::step]
    samples = rgb[y, x]
    design = np.column_stack((np.ones(len(x)), x, y))
    good = np.ones(len(x), bool)
    for _ in range(3):
        plane = np.linalg.lstsq(design[good], samples[good], rcond=None)[0]
        residual = samples - design @ plane
        noise = np.maximum(1e-6, 1.4826*np.median(np.abs(residual[good]), axis=0))
        good = (np.abs(residual) < 3*noise).all(axis=1)
        if good.sum() < 20:
            raise ValueError(tr("选区周围的天空估计不稳定，请调整边界。"))
    yy, xx = np.ogrid[:mask.shape[0], :mask.shape[1]]
    sky = plane[0] + xx[..., None]*plane[1] + yy[..., None]*plane[2]
    excess = (rgb - sky).astype(np.float32)
    signal = np.maximum(rgb - sky - noise, 0).astype(np.float32)
    if automatic:  # a hand-drawn outline can hold anything, so it is taken as it is
        signal *= along_trail(excess, polygon, (y, x), shape)
    if shape is not None:
        signal = shape_trail(signal, excess, noise.astype(np.float32), shape, origin)
    if coverage is not None:
        signal[coverage == 0] = 0
        mask = mask * coverage
    return signal, mask


def _wrap_period(model):
    chart = model["chart"]
    scale = chart.get("scale")
    if (chart.get("kind") in (1, 2, 5) and scale is not None and scale > 0
            and ("axes" not in chart or np.allclose(chart["axes"], np.eye(2), atol=1e-6))):
        return float(2 * np.pi * scale)
    return None


def _wrap_delta(delta, period):
    if period is None:
        return delta
    wrapped = np.array(delta, dtype=float, copy=True)
    wrapped[..., 0] = (wrapped[..., 0] + .5*period) % period - .5*period
    return wrapped


def _inverse(target, model, anchor, transform, period=None):
    """Invert the persisted forward model locally, verifying its pixel residual."""
    source = anchor + _wrap_delta(target - forward(anchor[None], model), period) @ transform.T
    for _ in range(8 if period is not None else 5):
        estimate = forward(source, model)
        delta = _wrap_delta(target - estimate, period)
        converged = np.linalg.norm(delta, axis=1) < .01
        if converged.all():
            break
        if period is not None:
            # A viewport can split a tile. Give each sample the same stopping point.
            delta[converged] = 0
        a = _wrap_delta(forward(source+[1, 0], model) - estimate, period)
        b = _wrap_delta(forward(source+[0, 1], model) - estimate, period)
        det = a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]
        if not np.isfinite(det).all() or np.any(np.abs(det) < 1e-10):
            raise ValueError(tr("选区经过投影奇点，请缩小选区。"))
        source += np.column_stack(((delta[:, 0]*b[:, 1]-delta[:, 1]*b[:, 0])/det,
                                   (a[:, 0]*delta[:, 1]-a[:, 1]*delta[:, 0])/det))
    return source


def _contains_projection_pole(edges, model):
    """Test singular directions inside the outline in the meteor camera's angular plane."""
    chart = model["chart"]
    kind = chart["kind"]
    if kind == 0:
        return False  # The rectilinear horizon already makes boundary samples non-finite.
    if kind == 4:
        poles = [[0, 0, -1]]
    elif kind == 6:
        poles = [[1, 0, 0], [-1, 0, 0]]
    else:
        poles = [[0, 1, 0], [0, -1, 0]]
    camera = model["camera"]
    rays = camera_rays(edges, np.asarray(camera["size"]), camera["kind"], camera["focal"],
                       np.asarray(camera["params"]))
    directions = np.asarray(poles) @ chart.get("pose", np.eye(3)) @ np.asarray(camera["orientation"]).T

    def angular_xy(vectors):
        radius = np.linalg.norm(vectors[:, :2], axis=1)
        angle = np.arctan2(radius, vectors[:, 2])
        return vectors[:, :2] * (angle / np.maximum(radius, 1e-15))[:, None]

    contour = angular_xy(rays).astype(np.float32)
    for ray, point in zip(directions, angular_xy(directions)):
        if ray[2] < 0 and np.linalg.norm(ray[:2]) < 1e-15:
            continue  # The backward optical axis is outside every supported camera image.
        if cv2.pointPolygonTest(contour, tuple(point), False) >= 0:
            return True
    return False


def _clipped_box(boundary, size, limit, *, periodic=False):
    clipped = np.any(boundary < -.5) or np.any(boundary > limit)
    if clipped:
        # Clip the sampled outline, not only its bounding rectangle. Both ends
        # may be outside while the middle still crosses the canvas.
        for axis, edge, sense in ((0, -.5, 1), (0, limit[0], -1),
                                  (1, -.5, 1), (1, limit[1], -1)):
            corners = []
            for a, b in zip(np.roll(boundary, 1, axis=0), boundary):
                a_in = (a[axis] - edge)*sense >= 0
                b_in = (b[axis] - edge)*sense >= 0
                if a_in != b_in:
                    corners.append(a + (b-a)*((edge-a[axis])/(b[axis]-a[axis])))
                if b_in:
                    corners.append(b)
            if len(corners) < 3:
                return None
            boundary = np.asarray(corners)
    if periodic or clipped:
        x, y = (boundary - boundary[0]).T
        if abs(x @ np.roll(y, -1) - y @ np.roll(x, -1)) <= 1e-8:
            return None
    low = np.maximum(0, np.floor(boundary.min(axis=0)).astype(int)-1)
    high = np.minimum(size, np.ceil(boundary.max(axis=0)).astype(int)+2)
    return low, high


def projected_regions(polygon, model, size):
    """Return pixel bounds for each visible copy of the projected outline."""
    polygon = np.asarray(polygon, dtype=float)
    if not np.isfinite(polygon).all():
        raise ValueError(tr("原片选区坐标无效，请检查选区。"))
    # Include curved edge extrema and repeat the first point to measure winding.
    edges = np.concatenate([np.linspace(a,b,max(2,int(np.linalg.norm(a-b)/4)+2))
                            for a,b in zip(polygon,np.roll(polygon,-1,axis=0))])
    boundary = forward(edges, model)
    singular = tr("选区经过投影奇点，请检查选区和星点定位。")
    limit = np.asarray(size) - .5
    finite = np.isfinite(boundary).all(axis=1)
    if not finite.all():
        if "distortion" not in model["chart"]:  # only a single-photo base has lens terms
            raise ValueError(singular)
        # A single photo ends at its lens range, past its corners: the NaN part of an outline is off the canvas.
        boundary = boundary[finite]
        if len(boundary) < 3:
            return [], True
    period = _wrap_period(model)
    if period is not None:
        boundary[:, 0] = np.unwrap(boundary[:, 0], period=period)
        if abs(boundary[-1, 0] - boundary[0, 0]) > .5*period:
            raise ValueError(singular)
    clipped = bool(not finite.all() or np.any(boundary < -.5) or np.any(boundary > limit))
    if clipped or period is not None:
        if np.linalg.matrix_rank(boundary - boundary[0]) < 2 or _contains_projection_pole(edges, model):
            raise ValueError(singular)
    if period is None:
        box = _clipped_box(boundary, size, limit)
        return ([box], clipped) if box is not None else ([], True)

    x, y = boundary.T
    first = int(np.ceil((-.5 - x.max()) / period))
    last = int(np.floor((limit[0] - x.min()) / period))
    boxes = []
    for k in range(first, last + 1):
        box = _clipped_box(boundary + [k*period, 0], size, limit, periodic=True)
        if box is None:
            continue
        low, high = box
        if boxes and np.all(low < boxes[-1][1]) and np.all(boxes[-1][0] < high):
            boxes[-1] = np.minimum(boxes[-1][0], low), np.maximum(boxes[-1][1], high)
        else:
            boxes.append(box)
    if abs(size[0] - period) <= 1.5:
        clipped = bool(np.any(y < -.5) or np.any(y > limit[1]))
    return boxes, clipped or not boxes


def projected_region(polygon, model, size):
    """Return the enclosing pixel bounds for callers that expect a single box."""
    boxes, clipped = projected_regions(polygon, model, size)
    if not boxes:
        empty = np.zeros(2, dtype=int)
        return (empty, empty), clipped
    if len(boxes) == 1:
        return boxes[0], clipped
    lows, highs = zip(*boxes)
    return (np.min(lows, axis=0), np.max(highs, axis=0)), clipped


def projected_outlines(polygon, model, size):
    """The outline of each visible copy of a selection, as canvas pixel polygons (for hit testing)."""
    polygon = np.asarray(polygon, dtype=float)
    edges = np.concatenate([np.linspace(a, b, max(2, int(np.linalg.norm(a-b)/4)+2))
                            for a, b in zip(polygon, np.roll(polygon, -1, axis=0))])
    outline = forward(edges, model)
    outline = outline[np.isfinite(outline).all(axis=1)]
    if len(outline) < 3:
        return []
    period = _wrap_period(model)
    if period is None:
        return [outline]
    outline[:, 0] = np.unwrap(outline[:, 0], period=period)
    copies = (outline + [turn*period, 0] for turn in (-1, 0, 1))
    return [copy for copy in copies if copy[:, 0].max() >= 0 and copy[:, 0].min() < size[0]]


def projected_box(polygon, model, size):
    box, _ = projected_region(polygon, model, size)
    return box


KEPT_TILE_BYTES = 256 * 1024**2
TILE_JOB_BYTES = 128 * 1024**2  # generous for one supersampled 48x24 tile


def _sample_tiles(boxes):
    for low, high in boxes:
        for top in range(low[1], high[1], 24):
            for left in range(low[0], high[0], 48):
                yield left, top, min(48, high[0]-left), min(24, high[1]-top)


def _outline_tiles(tiles, polygon, model, anchor, transform, period):
    """Drop output tiles whose samples all invert to points outside the outline, so they would be empty.

    A long diagonal trail fills little of its bounding box. Each tile's corners, edge midpoints and centre
    are inverted together; the outline test stays in source pixels, so it needs no projected outline
    (part of which may have none). Tiles are only dropped whole, because _inverse's iteration count,
    hence the last bits of each sample, depends on its tile-mates.
    """
    tiles = list(tiles)
    if not tiles:
        return tiles
    left, top, width, height = np.asarray(tiles, dtype=float).T
    half = np.array([0, .5, 1])
    x = left[:, None] - .5 + width[:, None]*np.tile(half, 3)
    y = top[:, None] - .5 + height[:, None]*np.repeat(half, 3)
    target = np.column_stack((x.ravel(), y.ravel()))
    try:
        points = _inverse(target, model, anchor, transform, period=period)
    except ValueError:
        return tiles  # no decision possible; the per-tile inversion reports what matters
    residual = np.linalg.norm(_wrap_delta(forward(points, model) - target, period), axis=1)
    points = points.reshape(-1, 9, 2)
    # 2 source px covers what a tile's image bulges past its nine probes.
    reach = np.linalg.norm(points - points[:, 4:5], axis=2).max(axis=1) + 2
    sure = (residual.reshape(-1, 9) < .05).all(axis=1)
    contour = polygon.astype(np.float32)
    return [tile for tile, centre, radius, known in zip(tiles, points[:, 4], reach, sure)
            if not known or cv2.pointPolygonTest(contour, (float(centre[0]), float(centre[1])), True) >= -radius]


def _resample(polygon, source, model, source_icc, base_icc, adobe, size, cancelled, *, clip=None, box=None,
              boxes=None, read_crop=None):
    shape, automatic = getattr(polygon, "trail", None), isinstance(polygon, Outline)
    polygon = np.asarray(polygon, dtype=float)
    if boxes is None:
        boxes = [box] if box is not None else projected_regions(polygon, model, size)[0]
    if clip is not None:
        boxes = [(np.maximum(low, clip[:2]), np.minimum(high, clip[2:])) for low, high in boxes]
    boxes = [(low, high) for low, high in boxes if np.all(np.greater(high, low))]
    if not boxes:
        return
    origin = np.maximum(0, np.floor(polygon.min(axis=0)).astype(int)-16)
    from_file = isinstance(source, (str, Path))
    source_size = np.asarray(model['camera']['size'], dtype=np.intp) if from_file else source.shape[1::-1]
    end = np.minimum(source_size, np.ceil(polygon.max(axis=0)).astype(int)+17)
    if from_file:
        crop = read_window(source, (*origin, *end))
    elif read_crop is not None:
        crop = read_crop((*origin, *end))
    else:
        crop = normalize(source[origin[1]:end[1], origin[0]:end[0]])
    if source_icc != base_icc:
        rgb = _convert_samples(crop[..., :3], source_icc, base_icc)
        crop = np.dstack((rgb, crop[..., 3])) if crop.shape[2] == 4 else rgb
    signal, mask = _sky_signal(crop, polygon-origin, adobe, shape, origin, automatic)
    anchor = polygon.mean(axis=0)
    if not np.isfinite(forward(anchor[None], model)).all():
        # Mostly past a single photo's lens range: start the inversion from the part that is on it.
        edges = np.concatenate([np.linspace(a,b,64) for a,b in zip(polygon,np.roll(polygon,-1,axis=0))])
        placed = forward(edges, model)
        on_canvas = ((placed > -.5) & (placed < np.asarray(size)-.5)).all(axis=1)
        if not on_canvas.any():
            return
        anchor = edges[on_canvas].mean(axis=0)
    center, dx, dy = forward(anchor+np.array([[0,0],[1,0],[0,1]]), model)
    period = _wrap_period(model)
    transform = np.linalg.inv(_wrap_delta(np.array([dx, dy]) - center, period).T)
    # Integrate in target pixel area, including partially covered edge pixels.
    sampling = int(np.clip(np.ceil(np.linalg.norm(transform, ord=2)), 4, 16))
    step = np.arange(sampling) / sampling + .5/sampling - .5
    support = mask.astype(np.float32)
    premultiplied = signal*support[...,None]
    if period is not None:
        # Keep bilinear sums invariant to OpenCV's vector/scalar split at a tile edge.
        premultiplied = premultiplied.astype(np.float64)
    edges = list(zip(polygon, np.roll(polygon, -1, axis=0)))

    def render(tile):
        left, top, width, height = tile
        x = (np.arange(left,left+width)[:,None]+step).ravel()
        y = (np.arange(top,top+height)[:,None]+step).ravel()
        xx,yy = np.meshgrid(x,y)
        target = np.column_stack((xx.ravel(),yy.ravel()))
        points = _inverse(target, model, anchor, transform, period=period)
        residual = _wrap_delta(forward(points, model) - target, period)
        if not np.isfinite(points).all() or not (np.linalg.norm(residual, axis=1) < .05).all():
            raise ValueError(tr("选区反投影未收敛，请检查选区和星点定位。"))
        grid = (points-origin).reshape(*xx.shape,2).astype(np.float32)
        alpha = cv2.remap(support,grid,None,cv2.INTER_LINEAR)
        flux = cv2.remap(premultiplied,grid,None,cv2.INTER_LINEAR)
        # Subpixel point-in-polygon keeps empty target pixels completely clear.
        inside = np.zeros(len(points), dtype=bool)
        px, py = points.T
        low, high = py.min(), py.max()
        for first, second in edges:
            # An edge wholly above or below every sample of the tile crosses none of them.
            if first[1] != second[1] and max(first[1], second[1]) > low and min(first[1], second[1]) <= high:
                crossed = (first[1] > py) != (second[1] > py)
                edge_x = first[0] + (py-first[1])*(second[0]-first[0])/(second[1]-first[1])
                inside ^= crossed & (px < edge_x)
        support_here = inside.reshape(xx.shape)
        alpha *= support_here
        flux *= support_here[..., None]
        return (np.s_[top:top+height,left:left+width],
               cv2.resize(alpha,(width,height),interpolation=cv2.INTER_AREA),
               cv2.resize(flux,(width,height),interpolation=cv2.INTER_AREA).astype(np.float32, copy=False))

    def wanted():  # ordered_map draws tiles on the caller's thread, where the cancel callback belongs
        for tile in _outline_tiles(_sample_tiles(boxes), polygon, model, anchor, transform, period):
            check(cancelled)
            yield tile

    # numpy and OpenCV release the GIL; results come back in tile order.
    yield from ordered_map(render, wanted(), TILE_JOB_BYTES, limit=4)  # 8 threads were no faster than 4


def _kept_tiles(cache, key, tiles):
    """One meteor's visible sample tiles. With a `cache`, a meteor resampled before is not read again,
    so ticking or unticking one only costs that meteor; blending the kept tiles gives the same pixels."""
    if cache is None:
        return tiles
    kept = cache.setdefault("tiles", {})
    found = kept.get(key)
    if found is None:
        found = [tile for tile in tiles if np.any(tile[1] > 0)]
        size = sum(alpha.nbytes + flux.nbytes for _, alpha, flux in found)
        if cache.get("tile_bytes", 0) + size > KEPT_TILE_BYTES:
            kept.clear()
            cache["tile_bytes"] = 0
        kept[key] = found
        cache["tile_bytes"] = cache.get("tile_bytes", 0) + size
    return found


def blend_signal(background, composite, layer, alpha, flux, adobe):
    # Leave holes and the panorama's feathered transparency intact in both TIFFs.
    active = (alpha > 0) & (background[...,3] == 65535)
    if not active.any():
        return
    # Normal straight-alpha layer; remove the source sky before adding the trail.
    current = composite[active,:3]
    a = alpha[active,None]
    color = _encoded(_linear(current,adobe)+flux[active]/a,
                     adobe)
    old = layer[active].astype(np.float64)
    prior = old[:,3:4]/65535
    combined = a + prior*(1-a)
    merged = (color*a+old[:,:3]*prior*(1-a))/combined
    layer[active] = np.column_stack((np.rint(merged),np.rint(combined*65535)))
    rgb = layer[active].astype(np.float64)
    composite[active,:3] = np.rint(background[active,:3]+
        (rgb[:,:3]-background[active,:3])*(rgb[:,3:4]/65535)).astype(np.uint16)


def straight_layer(base, composite, layer):
    maximum = np.iinfo(base.dtype).max
    original = base[...,:3].astype(np.float64)
    brightening = composite[...,:3].astype(np.float64)-original
    fraction = np.divide(brightening,maximum-original,out=np.zeros_like(brightening),where=original<maximum)
    if np.any(brightening < 0):
        # A general RGB ICC transform may decrease an individual channel.
        darkening = np.divide(-brightening, original, out=np.zeros_like(brightening), where=original>0)
        fraction = np.maximum(fraction, darkening)
    opacity = np.ceil(maximum*fraction.max(axis=2)).clip(0,maximum)
    visible = opacity>0
    layer[:] = 0
    layer[...,3] = opacity
    layer[visible,:3] = np.rint(original[visible]+brightening[visible]*(maximum/opacity[visible,None])).clip(0,maximum)


def _focus_window(polygon, model, size):
    """A candidate's projected box plus some surroundings, as (left, top, right, bottom)."""
    boxes, _ = projected_regions(polygon, model, size)
    if not boxes:
        raise ValueError(tr("该选区超出底图范围，不会出现在合成图中。"))
    low = np.min([box[0] for box in boxes], axis=0)
    high = np.max([box[1] for box in boxes], axis=0)
    margin = max(80, int((high - low).max()) // 4)
    return (*np.maximum(low - margin, 0).tolist(), *np.minimum(high + margin, size).tolist())


def _window_tiles(polygon, model, boxes, window):
    """The full render's own sample tiles that can show in `window`, each as its own box.

    Keeping the tile grid keeps the pixels identical: the inversion stops per tile.
    """
    left, top, right, bottom = window
    edges = np.concatenate([np.linspace(a, b, max(2, int(np.linalg.norm(a-b)/4)+2))
                            for a, b in zip(polygon, np.roll(polygon, -1, axis=0))])
    outline = forward(edges, model)
    near = np.zeros((bottom-top, right-left), np.uint8)
    if np.isfinite(outline).all():
        period = _wrap_period(model)
        shifts = (0,)
        if period is not None:
            outline[:, 0] = np.unwrap(outline[:, 0], period=period)
            shifts = (-period, 0, period)
        for shift in shifts:
            cv2.fillPoly(near, [np.rint(outline + [shift-left, -top]).astype(np.int32)], 1)
        reach = 7
    else:  # partly past a photo's lens range: the outline cannot be filled, so place the inside points
        low = np.floor(polygon.min(axis=0)).astype(int)
        inside = np.zeros(tuple((np.ceil(polygon.max(axis=0)).astype(int) - low + 1)[::-1]), np.uint8)
        cv2.fillPoly(inside, [np.rint(polygon - low).astype(np.int32)], 1)
        points = forward(np.concatenate([np.argwhere(inside[::2, ::2])[:, ::-1]*2 + low, edges]), model)
        x, y = np.rint(points[np.isfinite(points).all(axis=1)] - [left, top]).astype(int).T
        keep = (x >= 0) & (x < right-left) & (y >= 0) & (y < bottom-top)
        near[y[keep], x[keep]] = 1
        reach = 15
    near = cv2.dilate(near, np.ones((reach, reach), np.uint8))
    tiles = []
    for x, y, width, height in _sample_tiles(boxes):
        x0, y0 = max(x, left), max(y, top)
        x1, y1 = min(x+width, right), min(y+height, bottom)
        if x0 < x1 and y0 < y1 and near[y0-top:y1-top, x0-left:x1-left].any():
            tiles.append((np.array([x, y]), np.array([x+width, y+height])))
    return tiles


def _load_base(record, preview, cancelled, cache):
    """The decoded RGBA base with its colour data, kept in `cache` when the caller gives one."""
    key = "base", tuple(record["image_signature"])
    if cache is not None and key in cache:
        return cache[key]
    external = record.get("flavor") == "external"
    reference = record["image"]
    with tifffile.TiffFile(reference) as tif:
        page = tif.pages[0]
        base_icc, transfer = meteor_profile(page, external)
        options = tiff_color_options(page)
        if preview and external:
            from .external_tiff import preview_rgba
            base = preview_rgba(reference, page, cancelled)
        else:
            base = normalize(page.asarray(), associated=associated_alpha(page))
    if base.shape[2] == 3:
        base = np.dstack((base,np.full(base.shape[:2],65535,np.uint16)))
    loaded = base, base_icc, transfer, options
    if cache is not None:  # exports keep no second reference to a base that may be huge
        cache[key] = loaded
    return loaded


def _load_sky(project, preview, cache):
    meta = project["meteorcraft_ui"]
    mask = meta.get("target_sky_mask") or {}
    key = ("sky", tuple(meta["selected_reference"]["image_signature"]), mask.get("digest"),
           (mask.get("clouds") or {}).get("digest"),
           meta.get("cloud_dimming", True))
    if cache is not None and key in cache:
        return cache[key]
    sky = target_sky.load_meteor_mask(project, formal=not preview)
    if cache is not None:
        cache[key] = sky
    return sky


def warm_region_preview(project, cancelled, cache):
    """Fill `cache` before the first region preview: decoding the base dominates its time."""
    _load_base(project["meteorcraft_ui"]["selected_reference"], True, cancelled, cache)
    _load_sky(project, True, cache)


def _render(project, cancelled, *, preview=False, occluded=None, outside=None, in_base=None, layer_only=False,
            focus=None, cache=None):
    """`focus` (preview only) is (source id, candidate id): render just the window around that candidate,
    and return (pixels, window). `cache` is a dict the caller keeps to reuse the decoded base and sky mask."""
    from .stitch_meteor import check_migrated_sources
    check_migrated_sources(project)
    record = project["meteorcraft_ui"]["selected_reference"]
    external = record.get("flavor") == "external"
    if not external and record.get("flavor") != "desktop_stitch":
        raise ValueError(tr("请先选择流星底图。"))
    chart, _, deps = geometry(record)
    reference = record["image"]
    if reference != project["reference"] or signature(reference) != record["image_signature"]:
        raise ValueError(tr("底图已变化，请重新采用。"))
    identity = base_identity(record, chart, deps)
    from .ha_adoption import effect_inputs, active_effect, enhanced, overlay
    effect = active_effect(project)
    observed = [*deps, record["image_signature"]]
    if effect:
        observed.extend(effect_inputs(effect))
    base, base_icc, transfer, options = _load_base(record, preview, cancelled, cache)
    transform = None
    if tuple(record["size"]) != base.shape[1::-1]:
        from .external_tiff import coordinates
        transform = coordinates(record["size"], base.shape[1::-1])
    canvas = base.shape[1::-1]
    window = (0, 0, *canvas)
    if focus is not None:
        row = next(r for r in project["sources"] if r["id"] == focus[0])
        model = row["stitch_alignment"]
        candidate = next(c for c in model["candidates"] if c["id"] == focus[1])
        window = _focus_window(blend_outline(row["path"], candidate),
                               model if transform is None else resized_model(model, canvas), canvas)
        base = base[window[1]:window[3], window[0]:window[2]]
    composite = base.copy()
    layer = np.zeros_like(base)
    accepted = 0
    skipped = 0
    has_unclipped_sky = False
    sky = None
    had_visible_signal = False
    for row in project["sources"]:
        if row.get("usage") not in ("both","meteor") or not row.get("meteor_enabled",row.get("enabled",True)):
            continue
        model = row.get("stitch_alignment",{})
        chosen = [c for c in model.get("candidates",[]) if c.get("decision")=="accepted"]
        if not chosen:
            continue
        if is_base_frame(row, record):  # already in the base: compositing it would double the trail
            skipped += len(chosen)
            if in_base is not None:
                in_base.extend(f"{row['id']} · {c.get('id','流星')}" for c in chosen)
            continue
        if sky is None:
            sky = _load_sky(project, preview, cache)
        if not current_alignment(row, binding(row["path"], reference), identity):
            raise ValueError(tr("{v0} 的定位已变化，请重新检查。", v0=row['id']))
        # The candidate list is already in `chosen`; copying it with the projection is half of a cached preview.
        model = {key: value for key, value in model.items() if key != "candidates"}
        if transform is not None:
            model = resized_model(model, canvas)
        observed.append(row["binding"][1])
        # What a resampled tile depends on, with the outline and colour: the original and its projection.
        stamp = None if cache is None or focus is not None else repr((row["binding"][1], sorted(model.items()), canvas))
        check(cancelled)
        source = None
        for candidate, polygon in zip(chosen, blend_outlines(row["path"], chosen)):
            accepted += 1
            if polygon is None:  # the same trail as a longer outline of this frame
                continue
            boxes, clipped = projected_regions(polygon, model, canvas)
            if not boxes:
                if outside is not None:
                    outside.append(f"{row['id']} · {candidate.get('id','流星')}")
                continue
            if focus is not None:
                boxes = _window_tiles(np.asarray(polygon, dtype=float), model, boxes, window)
                if not boxes:
                    continue
            if source is None:
                with tifffile.TiffFile(row["path"]) as tif:
                    page = tif.pages[0]
                    source_icc,_ = meteor_profile(page, external)
                    source = row['path']
            visible = False
            before_mask = after_mask = False
            tiles = _resample(polygon,source,model,source_icc,base_icc,transfer,canvas,cancelled,boxes=boxes)
            if stamp is not None:
                tiles = _kept_tiles(cache, (stamp, repr(polygon), isinstance(polygon, Outline), base_icc, transfer), tiles)
            for area,alpha,flux in tiles:
                if np.any(alpha > 0):
                    visible = True
                    before_mask |= bool(np.any(flux > 0))
                    alpha, flux = target_sky.clip_signal(sky, transform, area, alpha, flux)
                    if not clipped and np.any(alpha > 0):
                        has_unclipped_sky = True
                    after_mask |= bool(np.any(flux > 0))
                    if focus is not None:  # a tile can reach past the window
                        area, alpha, flux = _into_window(area, alpha, flux, window)
                    blend_signal(base[area], composite[area], layer[area], alpha, flux, transfer)
            if focus is None and not visible and not clipped:
                raise ValueError(tr("{v0} 的选区没有覆盖输出像素。", v0=row['id']))
            had_visible_signal |= before_mask
            if occluded is not None and before_mask and not after_mask:
                occluded.append(f"{row['id']} · {candidate.get('id','流星')}")
        del source
    check(cancelled)
    if preview:
        if any(signature(item[0]) != item for item in observed):
            raise ValueError(tr('输入在预览期间发生变化，请重新检查。'))
        if layer_only or effect:
            for top in range(0,base.shape[0],128):
                check(cancelled)
                area = slice(top,top+128)
                straight_layer(base[area],composite[area],layer[area])
        if effect and not layer_only:
            composite = overlay(enhanced(base, effect, window, transform), layer)
        output = layer if layer_only else composite
        pixels = display_meteor_pixels(output, base_icc, transfer)
        return pixels if focus is None else (pixels, window)
    if not accepted:
        raise ValueError(tr("保留的流星都来自底图本身的原片，轨迹已在底图中，没有可合成的流星。") if skipped
                         else tr("请先在流星原片上确认至少一个保留选区。"))
    for top in range(0, base.shape[0], 128):
        area = slice(top, top+128)
        straight_layer(base[area], composite[area], layer[area])
    if has_unclipped_sky and not layer[...,3].any() and not had_visible_signal:
        raise ValueError(tr("选区内没有测得高于背景的轨迹信号，请检查选区。"))
    if effect:
        composite = overlay(enhanced(base, effect, (0, 0, *base.shape[1::-1]), transform), layer)
    return layer, composite, options, observed


def _into_window(area, alpha, flux, window):
    left, top, right, bottom = window
    rows, columns = area
    y0, y1 = max(rows.start, top), min(rows.stop, bottom)
    x0, x1 = max(columns.start, left), min(columns.stop, right)
    part = np.s_[y0-rows.start:y1-rows.start, x0-columns.start:x1-columns.start]
    return np.s_[y0-top:y1-top, x0-left:x1-left], alpha[part], flux[part]


def region_preview(project, source_id, candidates, candidate_id, cancelled, cache):
    """The composite preview around one candidate as if it were kept, before the user confirms it (R11).

    `candidates` are the source's rows as edited, not yet saved. Returns (pixels, occluded): the same
    pixels as that window of `preview_composite`.
    """
    record = project["meteorcraft_ui"]["selected_reference"]
    rows = [dict(item, decision="accepted") if item["id"] == candidate_id else item for item in candidates]
    sources = [{**row, "stitch_alignment": {**row["stitch_alignment"], "candidates": rows}}
               if row["id"] == source_id else row for row in project["sources"]]
    if is_base_frame(next(row for row in sources if row["id"] == source_id), record):
        raise ValueError(tr("该原片就是底图，轨迹已在底图中，不会重复合成。"))
    occluded = []
    pixels, _ = _render({**project, "sources": sources}, cancelled, preview=True, occluded=occluded,
                        focus=(source_id, candidate_id), cache=cache)
    return pixels, f"{source_id} · {candidate_id}" in occluded


def preview_composite(project, cancelled, *, occluded=None, outside=None, in_base=None, layer_only=False,
                      cache=None):
    """`cache` is a dict the caller keeps between previews: decoded base, sky mask and meteor tiles."""
    return _render(project, cancelled, preview=True, occluded=occluded, outside=outside, in_base=in_base,
                   layer_only=layer_only, cache=cache)


def export(project, parent, cancelled=lambda: False):
    layer, composite, options, observed = _render(project, cancelled)
    parent = Path(parent).resolve(strict=True)
    # Publish both files together while inheriting the user's output-directory permissions.
    stage = parent / (".meteor-" + uuid4().hex)
    stage.mkdir()
    pair = export_names.localized(export_names.PAIR)
    names = (pair["meteors"], pair["composite"])
    try:
        for filename,pixels in zip(names, (layer, composite)):
            check(cancelled)
            tifffile.imwrite(stage/filename,pixels,photometric="rgb",extrasamples="unassalpha",
                             compression="lzw",**options)
        check(cancelled)
        if any(signature(item[0])!=item for item in observed):
            raise ValueError(tr("输入在导出期间发生变化，请重新核对。"))
        destination = parent/(tr(export_names.FOLDERS["sample"])+uuid4().hex[:8])
        stage.rename(destination)
    finally:
        if stage.exists():
            for name in names:
                (stage/name).unlink(missing_ok=True)
            stage.rmdir()
    return destination
