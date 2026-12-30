"""Place meteor photographs on the spherical chart of the selected panorama."""
from .i18n import tr
import filecmp
import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from . import storage
from .external_placer import shift as local_shift
from .desktop_stitch import _Native, _composition_parts, _field_radius, _panorama_fields, _validate_alignment
from .hugin_geometry import tool
from .project import signature
from .raw_input import raw_identity
from .reuse_cache import fingerprint
from .stitch_stars import camera_rays, check, engine, monotone, peaks, rotation, solve_photo


_FIELD_VERSION = 2
_MAX_FIELD_BYTES = 2_000_000


def detail_record(record, preview):
    """Keep the adopted image's own seam and size when the panorama editor moves on."""
    result = dict(record)
    if (preview and record.get("stitch_geometry") and record["stitch_geometry"] == preview.get("stitch_geometry")
            and record["image_signature"] == preview.get("image_signature")):
        for field in ("preview_ownership", "native_size"):
            if preview.get(field):
                result.setdefault(field, preview[field])
    return result


def geometry(record):
    if record.get('flavor') == 'external':
        from .external_panorama import verified_chart
        stamp = signature(record['image'])
        if stamp != record.get('image_signature'):
            raise ValueError(tr("外部全景 TIFF 已变化，请重新选择底图并对齐。"))
        chart = verified_chart(record)
        if chart is None:
            raise ValueError(tr("外部全景尚无经留出星核对的投影，请先用有共同星场的流星原片自动对齐。"))
        return chart, None, [stamp]
    saved = record.get('stitch_geometry') or {}
    if not saved.get('sources'):
        raise ValueError(tr("这张工程底图尚未保存拼接几何，请重新生成并采用底图。"))
    deps = [saved.get('pto'), *saved['sources']]
    _check_signatures(deps)
    path = Path(deps[0][0])
    from .desktop_framing import unpack
    data = path.read_bytes()
    _, local = unpack(data)
    line,crop,_,layers,_ = _composition_parts(data)
    size = local["target"]["size"] if local else [crop[1]-crop[0], crop[3]-crop[2]]
    if list(record['size']) != size or len(layers) != len(deps)-1:
        raise ValueError(tr("底图画布或原片张数与拼接几何不一致，请重新生成底图。"))
    _validate_alignment(path, [Path(row[0]) for row in deps[1:]])
    if local:
        return {**local["target"], "raw_chart":local["base"]}, path, deps
    kind,w,h,fov = _panorama_fields(line)
    if kind not in (0,1,2,4,5,6):
        raise ValueError(tr("当前底图投影尚未支持流星定位。"))
    return dict(kind=kind, center=[(w-1)/2-crop[0],(h-1)/2-crop[2]],
                scale=w/(2*_field_radius(kind,fov/2)), size=record['size']), path, deps


def _check_signatures(deps):
    if any(not signed or signature(signed[0]) != signed for signed in deps):
        raise ValueError(tr("底图、拼接几何或参与拼接的原片已变化，请重新生成底图。"))


def base_identity(record, chart, deps):
    mode = record.get("external_align_mode")   # absent = auto, so projects saved before this key keep their alignment
    return {"image": record["image_signature"], "chart": chart, "geometry": deps, **({"align_mode": mode} if mode else {})}


def all_stitch_candidates_rejected(row):
    model = row.get("stitch_alignment")
    candidates = model.get("candidates") if isinstance(model, dict) else None
    return isinstance(candidates, list) and bool(candidates) and all(
        isinstance(candidate, dict) and candidate.get("decision") == "rejected" for candidate in candidates
    )


def is_base_frame(source, record):
    """Whether a source photo is the adopted base image itself, so its trails are already in the base."""
    base = record.get("image")
    # A JPEG meteor frame and the TIFF16 base developed from one raw differ byte for byte.
    identity = base and raw_identity(base)
    for path in {source.get("path"), source.get("original_path")}:
        if not path or not base:
            continue
        try:
            # filecmp also catches a copy of the frame; it stops at the first differing block.
            if (os.path.samefile(path, base) or filecmp.cmp(path, base, shallow=False)
                    or identity and raw_identity(path) == identity):
                return True
        except OSError:
            pass
    return False


def check_migrated_sources(project):
    for row in project.get("sources", []):
        if (row.get("stitch_migration_error") and row.get("usage") in ("both", "meteor")
                and row.get("meteor_enabled", row.get("enabled", True)) and not all_stitch_candidates_rejected(row)):
            raise ValueError(tr("{v0} 的新版底图落点待复查，请先核对。", v0=row['id']))


def current_alignment(source, binding, identity):
    if source.get("stitch_migration_error"):
        return False
    model = source.get("stitch_alignment")
    if not isinstance(model, dict) or source.get("binding") != binding or model.get("chart") != identity["chart"]:
        return False
    if "base_identity" in model:
        return model["base_identity"] == identity
    # Older projects record the source/target pair and the complete PTO identity.
    # Geometry validation also checks the PTO's image order against the live inputs.
    return model.get("geometry_signature") == identity["geometry"][0]


def chart_rays(points, chart):
    plane = (np.asarray(points)-chart['center'])/chart['scale']
    if "axes" in chart:
        plane = plane @ chart["axes"]
    rays = _plane_rays(plane, chart["kind"])
    if "distortion" in chart:
        rays = _distort(rays, chart["distortion"])
    return rays @ chart["pose"] if "pose" in chart else rays


def _distort(rays, coefficients, inverse=False):
    """Radial lens terms of stitch_stars.camera_rays on a rectilinear chart (a single-photo base)."""
    k1, k2 = coefficients
    rays = np.asarray(rays, dtype=float)
    radius = np.hypot(rays[:, 0], rays[:, 1])
    angle = np.arctan2(radius, rays[:, 2])
    if inverse:
        # The lens curve a(1 + k1 a^2 + k2 a^4) is monotone only up to its first turning point. A ray beyond
        # it would fold back onto the photo (a star outside the base landing on an unrelated base star).
        turns = [r.real for r in np.roots([5*k2, 3*k1, 1]) if abs(r.imag) < 1e-12 and r.real > 0]
        limit = min(np.sqrt(min(turns)), np.pi/2) if turns else np.pi/2
        curve = lambda a: a*(1+k1*a**2+k2*a**4)
        target = angle
        angle = np.minimum(target, limit)
        with np.errstate(divide="ignore", invalid="ignore"):  # a zero slope at the limit ends as NaN below
            for _ in range(12):  # Newton, kept inside the monotone range
                a2, a4 = angle**2, angle**4  # shared by value and slope: pow dominates meteor rendering
                angle = np.clip(angle - (angle*(1+k1*a2+k2*a4)-target) / (1+3*k1*a2+5*k2*a4), 0, limit)
        moved = np.where((target <= curve(limit)) & (np.abs(curve(angle)-target) < 1e-9), angle, np.nan)
    else:
        moved = angle*(1+k1*angle**2+k2*angle**4)
    ratio = np.sin(moved) / np.maximum(radius, 1e-12)
    return np.column_stack([rays[:, :2]*ratio[:, None], np.cos(moved)])


def _plane_rays(plane, kind):
    u,v = plane.T
    if kind==4:
        r2=u*u+v*v
        return np.column_stack([2*u,2*v,1-r2])/(1+r2)[:,None]
    if kind==0:
        ray=np.column_stack([u,v,np.ones_like(u)])
        return ray/np.linalg.norm(ray,axis=1)[:,None]
    if kind==6:
        return np.column_stack([np.tanh(u),np.sin(v)/np.cosh(u),np.cos(v)/np.cosh(u)])
    lat=v if kind==2 else np.arctan(v) if kind==1 else np.arctan(np.sinh(v))
    return np.column_stack([np.sin(u)*np.cos(lat),np.sin(lat),np.cos(u)*np.cos(lat)])


def chart_pixels(rays, chart):
    if "pose" in chart:
        rays = np.asarray(rays) @ np.asarray(chart["pose"]).T
    if "distortion" in chart:
        rays = _distort(rays, chart["distortion"], inverse=True)
    x,y,z=np.asarray(rays).T
    kind=chart['kind']
    with np.errstate(divide='ignore',invalid='ignore'):
        if kind in (0,4):
            den=z if kind==0 else 1+z
            xy=np.column_stack([x,y])/np.where(den>1e-10,den,np.nan)[:,None]
        elif kind==6:
            xy=np.column_stack([np.arcsinh(x/np.hypot(y,z)),np.arctan2(y,z)])
        else:
            slope=y/np.hypot(x,z)
            v=np.arctan(slope) if kind==2 else slope if kind==1 else np.arcsinh(slope)
            xy=np.column_stack([np.arctan2(x,z),v])
    if "axes" in chart:
        xy = xy @ np.asarray(chart["axes"]).T
    return xy*chart['scale']+chart['center']


def framed_points(points, chart):
    if "raw_chart" not in chart:
        return points
    return chart_pixels(chart_rays(points, chart["raw_chart"]), chart)


def correction_basis(xy,chart):
    u,v=((xy-chart['center'])/(chart['size'][0]*.18)).T
    return np.column_stack([np.ones(len(u)),u,v,u*u,v*v,u*v])


def forward(points, model):
    photo,chart=model['camera'],model['chart']
    rays=camera_rays(np.asarray(points),np.asarray(photo['size']),photo['kind'],photo['focal'],np.asarray(photo['params']))
    xy=chart_pixels(rays@np.asarray(photo['orientation']),chart)
    if 'correction' in model:
        xy+=correction_basis(xy,chart)@np.asarray(model['correction'])
    if 'local' in model:  # star-registered windows (external_placer), full near each centre
        xy+=local_shift(model['local'],xy)
    return xy


def source_stars(native, pto, index, path, chart, origin, cancelled):
    """Catalog stars of one stitched original and where the stitch put them on the canvas."""
    photo, points, _ = solve_photo(path, cancelled)
    ids, unique = _catalog_matches(photo, points)
    raw = native.transform(pto, np.column_stack([np.full(len(points), index), points]))
    raw[(raw == -1).all(axis=1)] = np.nan
    canvas = framed_points(raw - origin, chart)
    valid = unique & np.isfinite(canvas).all(axis=1) & ((canvas >= 0) & (canvas < chart["size"])).all(axis=1)
    if valid.sum() < 16:
        raise ValueError(tr("原片可辨星点不足。"))
    return dict(ids=ids[valid], canvas=canvas[valid], original=points[valid])


def _catalog_matches(photo, points):
    """The catalog star under each measured point of a solved photo, and which of those pairs are one to one."""
    rays = camera_rays(points, np.array(photo['size']), photo['kind'], photo['focal'], np.array(photo['params']))
    world = rays @ np.array(photo['orientation'])
    catalog = engine().star_table
    distance, indices = cKDTree(catalog[:, 2:5]).query(world)
    reverse = cKDTree(world).query(catalog[:, 2:5])[1]
    good = (reverse[indices] == np.arange(len(points))) & (distance < np.deg2rad(.2)) & (catalog[indices, 5] < 6)
    return indices, good


def _measure_field(record, chart, pto, deps, cancelled, progress):
    sources = [Path(row[0]) for row in deps[1:]]
    _, crop, _, _, _ = _composition_parts(pto.read_bytes())
    origin = np.array([crop[0], crop[2]])
    frames = {}
    with TemporaryDirectory(dir=storage.cache_dir('meteor-stitch')) as folder:
        native = _Native(Path(folder), cancelled)
        for i, path in enumerate(sources):
            check(cancelled)
            progress(tr("从拼接原片识别星点 · {v0}", v0=path.name))
            try:
                frames[i] = source_stars(native, pto, i, path, chart, origin, cancelled)
            except ValueError:
                continue
    if not frames:
        raise ValueError(tr("拼接原片中未找到可识别的星场，请在底图重叠区补选同名星。"))
    return chart, frames, deps


def _field_record(prepared, key):
    _, frames, _ = prepared
    return dict(key=key, frames={str(i): {name: values.tolist() for name, values in stars.items()}
                                 for i, stars in frames.items()})


def _read_field(path, key, chart, pto, deps):
    with storage.cache_file(path).open('rb') as stream:
        raw = stream.read(_MAX_FIELD_BYTES + 1)
    if len(raw) > _MAX_FIELD_BYTES:
        raise ValueError(tr('底图星场缓存过大。'))
    data = json.loads(raw)
    if data['key'] != key:
        raise ValueError(tr('底图星场缓存与工程依据不一致。'))
    catalog_size, frames = len(engine().star_table), {}
    for index, stars in data['frames'].items():
        ids = np.asarray(stars['ids'])
        canvas, original = (np.asarray(stars[name], dtype=np.float64) for name in ('canvas', 'original'))
        if (not 0 <= int(index) < len(deps) - 1 or ids.ndim != 1 or ids.dtype.kind != 'i' or not 16 <= len(ids) <= 500
                or ids.min() < 0 or ids.max() >= catalog_size or canvas.shape != (len(ids), 2)
                or original.shape != canvas.shape or not np.isfinite(canvas).all() or not np.isfinite(original).all()):
            raise ValueError(tr('底图星场缓存结构无效。'))
        frames[int(index)] = dict(ids=ids, canvas=canvas, original=original)
    if not frames:
        raise ValueError(tr('底图星场缓存结构无效。'))
    return chart, frames, deps


def prepare(record, cancelled, progress):
    chart, pto, deps = geometry(record)
    observed = [record['image_signature'], *deps]
    _check_signatures(observed)
    check(cancelled)
    cache_path = None
    try:
        database = storage.ROOT / 'resources/catalogs/tetra3-default.npz'
        tools = [signature(database), signature(tool('pano_trafo'))]
        key = fingerprint([_FIELD_VERSION, base_identity(record, chart, deps), tools])
        cache_path = storage.cache_dir('meteor-stitch-fields') / (key + '.json')
        result = _read_field(cache_path, key, chart, pto, deps)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError):
        result = None
    if result is not None:
        _check_signatures([*observed, *tools])
        check(cancelled)
        try:
            os.utime(storage.cache_file(cache_path), None)
        except (OSError, ValueError):
            pass
        progress(tr('复用工程底图星场'))
        return result
    result = _measure_field(record, chart, pto, deps, cancelled, progress)
    _check_signatures(observed)
    check(cancelled)
    if cache_path is not None:
        _check_signatures(tools)
        try:
            field = _field_record(result, key)
            payload = json.dumps(field, ensure_ascii=False, allow_nan=False, indent=2).encode('utf-8')
            if len(payload) <= _MAX_FIELD_BYTES:
                storage.save_cache_index(cache_path, field)
        except (OSError, ValueError) as error:
            logging.getLogger(__name__).warning(tr('底图星场缓存未保存：%s'), error)
    return result


def _local_sky(stars, chart):
    """Sky-to-canvas mapping around one stitched original, fitted on the stars the check below never uses."""
    hip = engine().star_catalog_IDs.reshape(-1)
    fit = hip[stars['ids']] % 4 != 0
    if fit.sum() < 12:
        return None
    sky = engine().star_table[stars['ids'][fit], 2:5].astype(float)
    canvas = stars['canvas'][fit]
    u, _, vt = np.linalg.svd(chart_rays(canvas, chart).T @ sky)
    orient = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt
    xy = chart_pixels(sky @ orient.T, chart)
    basis = correction_basis(xy, chart)
    correction = least_squares(lambda c: (basis @ c.reshape(6, 2) + xy - canvas).ravel(),
                               np.linalg.lstsq(basis, canvas - xy, rcond=None)[0].ravel(),
                               loss='soft_l1', f_scale=.85).x.reshape(6, 2)
    return orient, correction, stars['ids'][fit]


def solve(path,prepared,cancelled, *, measurements=None):
    chart, frames, deps = prepared
    photo,points,seeds=(solve_photo(path,cancelled) if measurements is None else
                        solve_photo(path,cancelled,measurements=measurements))
    catalog=engine().star_table
    hip=engine().star_catalog_IDs.reshape(-1)
    indices,good=_catalog_matches(photo,points)
    # The originals sharing the most stars with this photo saw the same part of the sky.
    nearest = sorted(frames, key=lambda i: -np.isin(indices[good], frames[i]['ids']).sum())
    checked = 0
    for frame in nearest[:4]:
        check(cancelled)
        stars = frames[frame]
        local = _local_sky(stars, chart)
        if local is None:
            continue
        orient, co, fitted = local
        camera = {**photo, 'orientation': (np.array(photo['orientation']) @ orient.T).tolist()}
        model = dict(camera=camera, chart=chart, correction=co.tolist())
        predicted = forward(points, model)
        row = {int(star): n for n, star in enumerate(stars['ids'])}
        # Held out: stars neither camera fit used, identified by catalog position on both photos.
        use = np.array([n for n in np.flatnonzero(good & (hip[indices] % 4 == 0) & ~np.isin(indices, seeds))
                        if int(indices[n]) in row], dtype=int)
        if len(use) < 5:
            checked = max(checked, len(use))
            continue
        targets = np.array([stars['canvas'][row[int(indices[n])]] for n in use])
        errors = np.linalg.norm(predicted[use] - targets, axis=1)
        if not np.percentile(errors, 95) <= 3 * chart['size'][0] / 1600:
            checked = max(checked, len(use))
            continue
        name = Path(deps[1 + frame][0]).name
        shared = [n for n in np.flatnonzero(good) if int(indices[n]) in row]
        model['original_pairs'] = [dict(hip=int(hip[indices[n]]), source=points[n].tolist(), frame=name,
                                         original=stars['original'][row[int(indices[n])]].tolist(),
                                         canvas=stars['canvas'][row[int(indices[n])]].tolist()) for n in shared]
        model["seed_hip"] = hip[np.unique(np.r_[seeds, fitted])].astype(int).tolist()
        model['holdout'] = [dict(hip=int(hip[indices[n]]), source=points[n].tolist(), target=target.tolist(),
                                 predicted=predicted[n].tolist()) for n, target in zip(use, targets)]
        return model, dict(holdout_stars=len(use), holdout_median_px=float(np.median(errors)),
                           holdout_p95_px=float(np.percentile(errors, 95)))
    raise ValueError(tr("独立星核对未通过（{v0} 颗），请补选分散的同名星。", v0=checked))


def manual_fit(source,target,size,chart, *, holdout=None, estimate_focal=False):
    """Reserve distributed pairs before solving the new photograph's camera."""
    model, metrics = fit_camera_candidate(source,target,size,chart,holdout=holdout,estimate_focal=estimate_focal)
    p95 = metrics['holdout_p95_px']
    if p95 > 3*chart['size'][0]/1600:
        raise ValueError(tr("补点后的留出星 P95 {p95:.2f} px，请检查点序或在轨迹周围增加同名星。", p95=p95))
    return model, metrics


def fit_camera_candidate(source,target,size,chart, *, holdout, estimate_focal):
    """Fit a physical camera. Callers must validate accuracy before adopting it."""
    from scipy.spatial.transform import Rotation
    source,target=np.asarray(source,float),np.asarray(target,float)
    size=np.asarray(size,float)
    if source.shape!=target.shape or source.ndim!=2 or source.shape[1]!=2 or len(source)<8:
        raise ValueError(tr("请依次选择至少 8 对同名星，包括轨迹附近的星。"))
    for xy,extent in ((source,size),(target,np.asarray(chart['size']))):
        if not np.isfinite(xy).all() or np.any(xy<0) or np.any(xy>extent-1):
            raise ValueError(tr("点选坐标超出图像。"))
        if (cKDTree(xy).query(xy,k=2)[0][:,1]<2).any():
            raise ValueError(tr("有重复或过近的星，请选择分散的同名星。"))
        sv=np.linalg.svd(xy-xy.mean(axis=0),compute_uv=False)
        if sv[1]<.07*sv[0]:
            raise ValueError(tr("星点接近直线，请在两侧补点。"))
    direction=chart_rays(target,chart)
    hold=np.arange(len(source))%4==0 if holdout is None else np.asarray(holdout, dtype=bool)
    if hold.shape != (len(source),) or hold.sum()<2 or (~hold).sum()<4:
        raise ValueError(tr("留出星分布不足，请在重叠区四周补点。"))
    focal = size[0]*.4
    if estimate_focal:
        # The angular scale of training pairs also supports narrow telescope fields.
        from scipy.spatial.distance import pdist
        sample = np.flatnonzero(~hold)
        sample = sample[np.linspace(0,len(sample)-1,min(100,len(sample)),dtype=int)]
        angles = 2*np.arcsin(np.clip(pdist(direction[sample])/2,0,1))
        usable = angles > 1e-7
        if usable.any():
            focal = float(np.median(pdist(source[sample])[usable]/angles[usable]))
    best=None
    for kind in ('rectilinear','equidistant'):
        zero=np.zeros(8)
        initial=rotation(camera_rays(source[~hold],size,kind,focal,zero),direction[~hold])
        def make(v):
            params=zero.copy()
            params[3],params[6]=v[3:]
            camera=dict(params=params.tolist(),size=size.tolist(),focal=focal,kind=kind,
                        orientation=(initial@Rotation.from_rotvec(v[:3]).as_matrix()).tolist())
            return dict(camera=camera,chart=chart)
        def residual(v):
            delta=forward(source[~hold],make(v))-target[~hold]
            return np.nan_to_num(delta,nan=1e5,posinf=1e5,neginf=-1e5).ravel()
        v=least_squares(residual,np.zeros(5),bounds=([-1,-1,-1,-1.4,-.25],[1,1,1,1.4,.25]),
                        loss='soft_l1').x
        cost=np.mean(residual(v)**2)
        if best is None or cost<best[0]:
            best=cost,make(v)
    model=best[1]
    pred=forward(source,model)
    errors=np.linalg.norm(pred-target,axis=1)
    p95=float(np.percentile(errors[hold],95))
    camera = model['camera']
    physical = monotone(source,size,camera['kind'],camera['focal'],np.array(camera['params']))
    if not physical or not np.isfinite(errors).all():
        raise ValueError(tr("拟合的镜头投影不可逆或星点落在无效区域。"))
    model['holdout']=[dict(source=a.tolist(),target=b.tolist(),predicted=c.tolist())
                      for a,b,c in zip(source[hold],target[hold],pred[hold])]
    return model,dict(point_count=len(source),holdout_stars=int(hold.sum()),holdout_p95_px=p95,
                      holdout_median_px=float(np.median(errors[hold])),residuals_px=errors.tolist())

def locate_candidates(path, model, reference, cancelled):
    """Keep local evidence beside each candidate; whole-field accuracy alone is insufficient."""
    import tifffile
    from .external_tiff import visible_outlines
    from .meteor_detect import detect
    check(cancelled)
    found = detect(path)
    check(cancelled)
    placed = [None] * len(found["candidates"])
    if model.get("star_placed"):  # registers stars beside each streak and adds its windows to the model, in place
        from .external_panorama import place_candidates
        placed = place_candidates(path, model, reference, [np.asarray(c["polygon"]) for c in found["candidates"]], cancelled)
    outlines = [forward(item["polygon"], model) for item in found["candidates"]]
    with tifffile.TiffFile(reference) as tif:
        width = tif.pages[0].imagewidth
        visibility = visible_outlines(tif, outlines, cancelled)
    measured = np.array([row["target"] for row in model["holdout"]])
    predicted = np.array([row["predicted"] for row in model["holdout"]])
    camera = model["camera"]
    candidates = []
    for item, outline, visible, star in zip(found["candidates"], outlines, visibility, placed):
        points = np.asarray(item["polygon"])
        seen = {key: item[key] for key in ("smear", "blinks") if key in item}
        if star is not None:
            seen["star_placed"] = bool(star.accept)
            seen["star_held_out"] = star.held_out
        if not np.isfinite(outline).all():
            candidates.append(dict(id=item["id"], source=item["polygon"], target=[], local_status=tr("超出投影范围"), **seen))
            continue
        center = outline.mean(axis=0)
        distances = np.linalg.norm(measured-center, axis=1)
        idx = int(np.argmin(distances))
        in_domain = monotone(points,np.asarray(camera["size"]),camera["kind"],camera["focal"],np.asarray(camera["params"]))
        supported = (visible and in_domain and max(cKDTree(measured).query(outline)[0]) <= width*.04)
        candidates.append(dict(id=item["id"], source=item["polygon"], target=outline.tolist(),
                               local_status=tr("附近有核对星") if supported else tr("轨迹位置待核对"),
                               nearest_distance_px=float(distances[idx]),
                               nearest_error_px=float(np.linalg.norm(predicted[idx]-measured[idx])), **seen))
    return candidates
