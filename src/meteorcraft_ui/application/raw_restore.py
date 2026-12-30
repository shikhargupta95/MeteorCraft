"""Which photos a job is about to read, so that emptied raw developments are rebuilt before it starts."""
from meteor_align import raw_input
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
