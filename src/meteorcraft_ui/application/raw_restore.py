"""Which raw developments a job is about to read, and which may be emptied to free space."""
import os

from meteor_align import raw_frames, raw_input
from meteor_align.project import spherical_reference

from ..backend.preparation import mapping
from ..backend.relative_tools import RelativeBackend
from .meteors import review_for

_ALIGNED = ("stitch_manual", "stitch_spherical")


def developed(rows):
    """The rows that can be hollow at all: those that came from a raw."""
    return [row for row in rows if row.get("path")
            and str(row.get("original_path") or "").lower().endswith(tuple(raw_input.RAW_SUFFIXES))]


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
