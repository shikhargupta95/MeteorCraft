"""Aligned meteor candidates -> radiant trails -> auto-selection on the project.

A candidate is selected by its `decision`. `auto` marks a decision made here, which a later run
may change; a `manual` candidate, or a decided one without `auto`, belongs to the user.
"""
import logging
from datetime import date
from pathlib import Path

import numpy as np
from PIL import Image

from . import meteor_filter, radiant, showers
from .batch_solver import frame_metadata
from .i18n import tr
from .stitch_meteor import chart_pixels, chart_rays, forward
from .stitch_meteor_layer import projected_regions
from .stitch_stars import camera_rays, engine, monotone, rotation

_SOURCE_PIXELS = 2  # detection's own endpoint error, a floor under a very good alignment
_SAME = 2.  # deg: a stored tick belongs to the radiant this close to it; narrower than a radiant's own width


def endpoints(polygon):
    """The two ends of a trail outline, along its long axis (vertex order is not reliable)."""
    points = np.asarray(polygon, dtype=float)
    centre = points.mean(axis=0)
    axis = np.linalg.svd(points - centre)[2][0]
    along = (points - centre) @ axis
    tip = .1 * np.ptp(along)
    return np.array([points[along <= along.min() + tip].mean(axis=0),
                     points[along >= along.max() - tip].mean(axis=0)])


def _rays(points, camera):
    """Source pixels to the chart's sky frame (ICRS when the chart has a pose)."""
    return camera_rays(np.asarray(points, dtype=float), np.asarray(camera["size"], dtype=float), camera["kind"],
                       camera["focal"], np.asarray(camera["params"])) @ np.asarray(camera["orientation"])


def icrs_rotation(models):
    """Rows of chart-frame rays @ result are ICRS. None when no model names a catalog star."""
    # Only an external chart's pose ends in ICRS; a locally framed panorama's pose stays in its own frame.
    if any("image_signature" in model["chart"] for model in models):
        return np.eye(3)
    named = [row for model in models for key in ("holdout", "original_pairs") for row in model.get(key, ()) if "hip" in row]
    if not named:  # nothing to rotate with: skip loading the star catalog (tens of MB) altogether
        return None
    index = {int(hip): row for row, hip in enumerate(np.asarray(engine().star_catalog_IDs).reshape(-1))}
    rays, stars = [], []
    for model in models:
        rows = [row for key in ("holdout", "original_pairs") for row in model.get(key, ()) if row.get("hip") in index]
        if rows:
            rays.extend(_rays([row["source"] for row in rows], model["camera"]))
            stars.extend(engine().star_table[[index[row["hip"]] for row in rows], 2:5].astype(float))
    return rotation(np.array(rays), np.array(stars)) if len(rays) >= 3 else None


def trail(polygon, model, to_icrs):
    """The radiant solver's start, end and sigma for one outline, or None outside the lens model."""
    camera = model["camera"]
    ends = endpoints(polygon)
    if not monotone(ends, np.asarray(camera["size"]), camera["kind"], camera["focal"], np.asarray(camera["params"])):
        return None
    start, end = _rays(ends, camera) @ to_icrs
    length = float(np.arccos(np.clip(start @ end, -1, 1)))
    if not length > 1e-6:
        return None
    error = _SOURCE_PIXELS / camera["focal"]
    holdout = model.get("holdout")
    if holdout:  # base pixels; measured as angles so the base's scale and projection do not matter
        measured = chart_rays([row["target"] for row in holdout], model["chart"])
        predicted = chart_rays([row["predicted"] for row in holdout], model["chart"])
        angles = np.arccos(np.clip(np.sum(measured * predicted, axis=1), -1, 1))
        error = max(error, float(np.percentile(angles, 95)))
    return dict(start=start, end=end, sigma=error / length)


def _exposure(path):
    try:
        with Image.open(path) as image:
            value = image.getexif().get_ifd(34665).get(33434)
        return float(value[0] / value[1] if isinstance(value, tuple) else value)
    except (OSError, TypeError, ValueError, ZeroDivisionError, IndexError):
        return None


def frame_numbers(sources):
    """{id: (frame number, exposure s)}. Numbers differ by 1 only for back-to-back exposures.

    Imported sets often skip frames, so a time gap longer than about one more exposure leaves a gap
    in the numbers. Without every capture time, file order stands in.
    """
    info = []
    for source in sources:
        try:
            time = frame_metadata(source["path"]).get("time_seconds")
        except (OSError, ValueError):
            time = None
        info.append((time, Path(source["path"]).name, source["id"], _exposure(source["path"])))
    if any(row[0] is None for row in info):
        ordered = sorted(info, key=lambda row: row[1])
        return {row[2]: (number, row[3]) for number, row in enumerate(ordered)}
    info.sort(key=lambda row: row[:2])
    gaps = np.diff([row[0] for row in info])
    typical = float(np.median(gaps)) if len(gaps) else 0.
    result, number = {}, 0
    for position, (_, _, key, exposure) in enumerate(info):
        if position:
            limit = exposure + max(exposure, 5) if exposure else 1.5 * typical
            number += 1 if gaps[position - 1] <= limit else 2
        result[key] = number, exposure
    return result


def _radec(ray):
    return [float(np.degrees(np.arctan2(ray[1], ray[0])) % 360), float(np.degrees(np.arcsin(np.clip(ray[2], -1, 1))))]


def _in_sky(ray, chart, to_icrs, mask):
    """True or False when a direction lands on the base's sky or ground; None outside the base."""
    with np.errstate(invalid="ignore"):
        x, y = chart_pixels((np.asarray(ray) @ to_icrs.T)[None], chart)[0]
    if not (np.isfinite([x, y]).all() and 0 <= x <= mask.shape[1] - 1 and 0 <= y <= mask.shape[0] - 1):
        return None
    return bool(mask[round(float(y)), round(float(x))] > 127)


def _ray(ra_dec):
    ra, dec = np.radians(ra_dec)
    return np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def resolve_antipode(result, chart, to_icrs, mask):
    """(radiant, other or None): the direction above the base's horizon, when the base can tell."""
    first = np.asarray(result["radiant"])
    if result["direction_measured"]:
        return first, None
    if mask is not None:
        here, there = (_in_sky(ray, chart, to_icrs, mask) for ray in (first, -first))
        if here or there is False:
            return first, None
        if there or here is False:
            return -first, None
    return first, -first


def _user_decided(item):
    return (bool(item.get("manual")) or str(item.get("id", "")).startswith("manual:")  # hand-drawn selections
            or (item.get("decision", "pending") != "pending" and not item.get("auto")))


def carry_decisions(previous, previous_binding, model, binding):
    """A re-solved frame detects afresh; give the user's decisions back to the same outlines."""
    if not previous or not previous_binding or previous_binding[1] != binding[1]:
        return
    kept = [item for item in previous.get("candidates") or () if _user_decided(item)]
    for item in model["candidates"]:
        for old in kept:
            if old["source"] == item["source"]:
                item.update({key: old[key] for key in ("decision", "manual", "outline") if key in old})
                if "outline" in old:  # the old target belongs to the old model
                    target = forward(np.asarray(old["outline"], dtype=float), model)
                    item["target"] = target.tolist() if np.isfinite(target).all() else []


def _visible(item, model, chart):
    # Not item["target"]: locate_candidates leaves it empty for a trail that runs partly off a
    # single-photo base, which the renderer still draws up to the edge.
    try:
        return bool(projected_regions(item.get("outline", item["source"]), model, chart["size"])[0])
    except ValueError:
        return False


def _reason(result):
    code = result.get("code")
    if code == "few":
        return tr("独立轨迹只有 {count} 条，辐射点至少需要 {needed} 条。", count=result["count"], needed=radiant.MIN_INLIERS)
    if code == "crossing":
        return tr("各轨迹的大圆没有交点。")
    if code == "members":
        return tr("最佳辐射点只有 {count} 条轨迹，至少需要 {needed} 条。", count=result["count"], needed=radiant.MIN_INLIERS)
    if code == "parallel":
        return tr("相符的轨迹几乎平行（相差 {angle:.1f}°），无法确定辐射点。", angle=result["angle"])
    if code == "chance":
        return tr("{count} 条相符轨迹仍属偶然范围（随机轨迹第 99 百分位为 {limit:.0f} 条）。",
                  count=result["significance"]["observed"], limit=result["significance"]["p99"])
    return tr("没有可用的轨迹。")


def _night(sources):
    """The capture date of the first frame that has one, or None."""
    for source in sources:
        try:
            time = frame_metadata(source["path"]).get("time_seconds")
        except (OSError, ValueError):
            continue
        if time is not None:
            return date.fromtimestamp(time)
    return None


def _near(a, b):
    """Within _SAME of each other; an antipode counts, as its pick keeps the same trails."""
    return abs(float(_ray(a) @ _ray(b))) >= np.cos(np.radians(_SAME))


def set_tick(ticks, position, ticked):
    """`ticks` ([RA, Dec, bool], the user's explicit choices) with the one at `position` replaced."""
    kept = [t for t in ticks or () if not _near(t[:2], position)]
    return kept if ticked is None else kept + [[float(position[0]), float(position[1]), bool(ticked)]]


def apply_ticks(record):
    """Set each radiant's `ticked`: the user's choice, else only the first (main) one."""
    for index, row in enumerate(record["radiants"]):
        position = row["ra_deg"], row["dec_deg"]
        row["ticked"] = next((t[2] for t in record.get("ticks") or () if _near(t[:2], position)), index == 0)


def decide(rows, record, chart):
    """Accept the members of the ticked radiants and reject the rest; the user's own decisions stay.

    `rows` are (model, candidate) pairs carrying the radiant_id (1-based) of `record["radiants"]`."""
    ticked = {number for number, row in enumerate(record["radiants"], 1) if row["ticked"]}
    for model, item in rows:
        if not _user_decided(item) and not item.get("not_meteor"):  # a non-meteor stays rejected
            member = item.get("radiant_id") in ticked
            item.update(decision="accepted" if member and _visible(item, model, chart) else "rejected", auto=True)


def _time(source):
    try:
        return frame_metadata(source["path"]).get("time_seconds")
    except (OSError, ValueError):
        return None


def _not_meteors(rows, trails, participating):
    """{row index: reason code}. Hand-drawn selections are the user's word and are never judged."""
    judged = {index for index, (_, item, _) in enumerate(rows) if not str(item.get("id", "")).startswith("manual:")}
    reasons = {index: "star_smear" for index in judged if rows[index][1].get("smear")}
    times = {source["id"]: _time(source) for source in participating} if len(trails) > 1 else {}
    moving = meteor_filter.moving_objects([dict(row, time=times.get(rows[row["id"]][2])) for row in trails
                                           if row["id"] in judged and row["id"] not in reasons])
    for index in judged - reasons.keys():
        blinks = rows[index][1].get("blinks")
        if blinks or index in moving:
            reasons[index] = "aircraft" if blinks else "satellite"
    return reasons


def select(aligned, participating, chart, mask=None, *, user=None, prefer=None, ticks=None, **options):
    """Solve the radiant over every candidate of `aligned` and write the automatic selection.

    Every significant radiant is listed in the record; the members of the ticked ones are selected.
    `aligned` are sources with a current stitch_alignment (changed in place), `participating` all
    enabled meteor sources (for capture order), `mask` the base's sky mask. `user` is a radiant
    [RA, Dec] the user set, used instead of solving; `prefer` the one they picked of an unresolved
    antipode pair, `ticks` their radiant ticks. Returns the record stored on the project, which carries
    all three for the next run.
    """
    log = logging.getLogger(__name__)
    models = [source["stitch_alignment"] for source in aligned]
    rows = [(source["stitch_alignment"], item, source["id"])
            for source in aligned for item in source["stitch_alignment"].get("candidates") or ()]
    for _, item, _ in rows:
        for key in ("radiant_id", "radiant_distance_deg", "star_trail", "not_meteor"):
            item.pop(key, None)
    to_icrs = icrs_rotation(models) if rows else None
    trails = []
    if to_icrs is not None:
        frames = frame_numbers(participating)
        for index, (model, item, source_id) in enumerate(rows):
            found = trail(item.get("outline", item["source"]), model, to_icrs)
            if found:
                number, exposure = frames[source_id]
                trails.append(dict(found, id=index, frame=number, exposure=exposure, directed=False))
    not_meteors = _not_meteors(rows, trails, participating)
    trails = [row for row in trails if row["id"] not in not_meteors]
    result = radiant.solve(trails, direction=None if user is None else _ray(user), **options)
    stars = set(result.get("star_trails", ()))
    record = dict(found=result["radiant"] is not None, candidates=len(rows) - len(not_meteors), trails=len(trails),
                  merged=len(result.get("merged", ())), star_trails=len(stars))
    record.update({key: list(value) for key, value in (("user", user), ("prefer", prefer), ("ticks", ticks))
                   if value is not None})
    record["radiants"] = []
    main, directions, members = None, [], {}
    if record["found"]:
        if user is None:
            main, other = resolve_antipode(result, chart, to_icrs, mask)
            # The solver's sign is arbitrary, so a picked direction is matched by position, not order.
            if other is not None and prefer is not None:
                if _ray(prefer) @ other > _ray(prefer) @ main:
                    main, other = other, main
                record["picked"] = True
            ra, dec = _radec(main)
            record.update(ra_deg=ra, dec_deg=dec, sigma_deg=list(result["sigma_deg"]),
                          observed=result["significance"]["observed"], p99=result["significance"]["p99"],
                          antipode=None if other is None else _radec(other))
        else:
            main = np.asarray(result["radiant"])
            record.update(ra_deg=float(user[0]), dec_deg=float(user[1]))
        record["inliers"] = len(result["inliers"])
        night = _night(participating)
        named = set()
        for number, found in enumerate((result, *result["others"]), 1):
            direction = main if number == 1 else resolve_antipode(found, chart, to_icrs, mask)[0]
            ra, dec = (record["ra_deg"], record["dec_deg"]) if number == 1 else _radec(direction)
            row = dict(ra_deg=ra, dec_deg=dec, inliers=len(found["inliers"]))
            if "significance" in found:  # a typed radiant has none
                row.update(sigma_deg=list(found["sigma_deg"]), observed=found["significance"]["observed"],
                           p99=found["significance"]["p99"])
            code = None if night is None else showers.identify(ra, dec, night)
            if code and code not in named:  # a second radiant beside a shower must not borrow its name
                named.add(code)
                row["shower"] = code
            record["radiants"].append(row)
            directions.append(direction)
            members.update(dict.fromkeys(found["inliers"], number))
        apply_ticks(record)
    else:
        record["reason"] = (tr("底图定位缺少可核对的星表恒星，无法确定天球朝向。")
                            if rows and to_icrs is None else _reason(result))
    if user is not None and record["found"] and record["inliers"] < radiant.MIN_INLIERS:  # applied all the same
        log.warning("radiant: the user's %s has only %d member trails (%d make one credible)",
                    record["user"], record["inliers"], radiant.MIN_INLIERS)
    by_index = {row["id"]: row for row in trails}
    for index, (model, item, _) in enumerate(rows):
        if index in stars:
            item["star_trail"] = True
        number = members.get(index)
        if number:
            item["radiant_id"] = number
        if record["found"] and index in by_index:  # to its own radiant; a sporadic to the main one
            normal = np.cross(by_index[index]["start"], by_index[index]["end"])
            off = abs(normal @ directions[(number or 1) - 1]) / np.linalg.norm(normal)
            item["radiant_distance_deg"] = float(np.degrees(np.arcsin(min(1., off))))
        if index in not_meteors:
            item["not_meteor"] = not_meteors[index]
            if not _user_decided(item):  # never blended unless the user ticks it
                item.update(decision="rejected", auto=True)
        elif not record["found"] and not _user_decided(item) and item.pop("auto", False):
            item["decision"] = "pending"
    if record["found"]:
        decide([(model, item) for model, item, _ in rows], record, chart)
    log.info("radiant: %s", record)
    return record
