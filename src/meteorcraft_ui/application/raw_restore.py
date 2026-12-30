"""Which raw developments a job is about to read, and which may be emptied to free space."""
import filecmp
import os
import shutil
import tempfile
from pathlib import Path

from meteor_align import raw_frames, raw_input, raw_workspace
from meteor_align.i18n import tr
from meteor_align.project import spherical_reference

from ..backend.preparation import mapping
from ..backend.relative_tools import RelativeBackend
from .meteors import review_for

_ALIGNED = ("stitch_manual", "stitch_spherical")


def developed(rows):
    """The rows that can be hollow at all: those that came from a raw."""
    return [row for row in rows if row.get("path")
            and str(row.get("original_path") or "").lower().endswith(tuple(raw_input.RAW_SUFFIXES))]


def redevelop(rows, progress=None, cancelled=None):
    """Develop `rows` from their raws again: {source id: path} of the TIFFs that came out different.

    Nothing is replaced unless every raw developed, so a failure or a cancel leaves the project as it was.
    An identical result leaves the old file alone: an adopted base is tied to its date and identity.
    """
    rows = developed(rows)
    missing = [row["original_path"] for row in rows if not os.path.isfile(row["original_path"])]
    if missing:
        raise ValueError(tr("找不到原始 RAW 文件，无法重新显影：{v0}", v0=missing[0]))
    folders, scratches, built, result = {}, [], [], {}
    for row in rows:
        folders.setdefault(str(Path(row["path"]).parent), []).append(row)
    shadows = raw_workspace.fix_shadows()
    try:
        for folder, group in folders.items():
            os.makedirs(folder, exist_ok=True)
            # Old and new exist side by side; a developed TIFF already deleted is about three raws large.
            required = sum(os.path.getsize(row["path"]) if os.path.isfile(row["path"])
                           else 3 * os.path.getsize(row["original_path"]) for row in group)
            space = raw_workspace.space_report(required, folder)
            if not space["enough"]:
                raise ValueError(tr("磁盘空间不足，无法重新显影：需要 {need}，剩余 {free}。",
                                    need=_gigabytes(required + space["reserve"]), free=_gigabytes(space["free"])))
            scratches.append(tempfile.mkdtemp(prefix=".reset-", dir=folder))
            made = {item["raw"]: item for item in raw_input.develop(
                [row["original_path"] for row in group], scratches[-1], progress, cancelled, shadows=shadows)}
            if cancelled and cancelled():
                raise InterruptedError
            for row in group:
                item = made.get(str(row["original_path"]))
                if item is None or "error" in item:
                    raise ValueError((item or {}).get("error") or tr("显影进程异常退出，未能显影此文件。"))
                built.append((row["id"], row["path"], item["path"],
                              raw_input.developed_path(row["original_path"], folder, shadows)))
        for source_id, old, new, target in built:
            if os.path.normcase(target) == os.path.normcase(old) and os.path.isfile(old) \
                    and filecmp.cmp(new, old, shallow=False):
                continue
            os.replace(new, target)
            result[source_id] = str(target)
    finally:
        for scratch in scratches:
            shutil.rmtree(scratch, ignore_errors=True)
    return result


def _gigabytes(size):
    return f"{size / 1024 ** 3:.1f} GB"


def _enabled(session, project, purpose):
    return [row for row in project.get("sources", []) if session._backend.enabled(row, purpose)]


def kept(project):
    """Photos with a hand-drawn outline or an accepted candidate: what previews and exports composite."""
    frames = mapping(review_for(project).get("frames"))
    def keeps(row):
        candidates = (mapping(row.get("stitch_alignment")).get("candidates") or [],
                      mapping(frames.get(row["id"])).get("candidates") or [])
        return (row.get("polygons")
                or any(item.get("decision") == "accepted" for item in candidates[0])
                or any(item.get("status") == "accepted" for item in candidates[1]))
    return [row for row in project.get("sources", []) if keeps(row)]


def releasable_rows(project):
    """Aligned meteor frames with every candidate rejected, on a stitched or external base.

    Judged from the project alone; free_plan() then checks the files. Base photos, outlines, kept and
    undecided candidates, and the relative route, which matches frames against each other, are left full.
    """
    record = mapping(mapping(project.get("meteorcraft_ui")).get("selected_reference"))
    if record.get("flavor") not in ("desktop_stitch", "external") or not spherical_reference(project):
        return []
    held = {os.path.normcase(path) for path in (project.get("reference"), record.get("image")) if path}
    held_ids = {row["id"] for row in kept(project)}
    rows = []
    for row in developed(project.get("sources", [])):
        candidates = mapping(row.get("stitch_alignment")).get("candidates")
        if (row.get("usage") == "meteor" and row["id"] not in held_ids
                and not row.get("relinked_review") and not row.get("stitch_migration_error")
                and mapping(row.get("calibration")).get("mode") in _ALIGNED
                and isinstance(candidates, list) and all(item.get("decision") == "rejected" for item in candidates)
                and os.path.normcase(row["path"]) not in held):
            rows.append(row)
    return rows


def releasable_size(rows):
    """(count, bytes) still full among `rows`, from the file system alone: cheap enough for a page refresh."""
    sizes = []
    for row in rows:
        try:
            size, used = os.stat(row["path"]).st_size, raw_frames.allocated(row["path"])
        except OSError:
            continue
        if used > size // 2:  # an emptied photo takes a small fraction of its size
            sizes.append(used)
    return len(sizes), sum(sizes)


def free_plan(session, project):
    """[dict(path, raw, bytes)] that may be emptied now; reads files, so not for the GUI thread."""
    from meteor_align import external_panorama, stitch_meteor

    rows = releasable_rows(project)
    if not rows:
        return []
    record = project["meteorcraft_ui"]["selected_reference"]
    if record["flavor"] == "external":
        chart, deps = external_panorama.verified_chart(record), [record.get("image_signature")]
    else:
        chart, _, deps = stitch_meteor.geometry(record)
    if not chart:
        return []
    identity = stitch_meteor.base_identity(record, chart, deps)
    held = {os.path.normcase(item[0]) for item in deps}
    binder = RelativeBackend(session._backend).project
    plan = []
    for row in rows:
        try:
            binding = binder.binding(row["path"], record["image"])
            if (os.path.normcase(binding[1][0]) in held
                    or not stitch_meteor.current_alignment(row, binding, identity)
                    or stitch_meteor.is_base_frame(row, record)):
                continue
            size = raw_frames.releasable(row["path"], row["original_path"])
        except (ValueError, OSError):
            continue
        if size:
            plan.append(dict(path=row["path"], raw=row["original_path"], bytes=size))
    return plan


def processing_rows(session, kind, purpose="base", settings=None, source_ids=None):
    """The photos a processing task of this kind reads."""
    project = getattr(session, "project", None) or {}
    if kind == "settings":  # photo headers only, which an emptied file still has
        return []
    if kind in ("classify", "solve"):
        rows = _enabled(session, project, purpose)
        return rows if source_ids is None else [row for row in rows if row["id"] in source_ids]
    if kind == "meteor_detect":
        return _enabled(session, project, "meteor")
    if kind == "meteor_preview" and (settings or {}).get("view") in ("source", "aligned"):
        return [row for row in project.get("sources", []) if row["id"] == settings.get("source_id")]
    return kept(project)


def align_rows(session, project, group_id):
    """The photos star alignment will open: those without a checked alignment, and its lens samples."""
    from meteor_align import external_panorama, stitch_meteor

    rows = [row for row in _enabled(session, project, "meteor")
            if group_id is None or row.get("group_id", "ungrouped") == group_id]
    record = mapping(mapping(project.get("meteorcraft_ui")).get("selected_reference"))
    if not developed(rows) or not spherical_reference(project):
        return rows
    external = record.get("flavor") == "external"
    if external:
        chart = external_panorama.verified_chart(record)
        deps = [record.get("image_signature")]
    else:
        chart, _, deps = stitch_meteor.geometry(record)
    identity = stitch_meteor.base_identity(record, chart, deps) if chart else None
    pending, binder = [], RelativeBackend(session._backend).project
    for row in rows:
        try:
            binding = binder.binding(row["path"], record["image"])
        except (ValueError, OSError):
            continue
        model = mapping(row.get("stitch_alignment"))
        candidates = model.get("candidates")
        if (identity and mapping(row.get("calibration")).get("mode") in _ALIGNED
                and stitch_meteor.current_alignment(row, binding, identity) and isinstance(candidates, list)
                and all("smear" in item or item["id"].startswith("manual:") for item in candidates)):
            continue
        pending.append(row)
    if not pending or not external:
        return pending
    sample = set(external_panorama.lens_sample([row["path"] for row in rows]))
    return pending + [row for row in rows if row["path"] in sample and row not in pending]
