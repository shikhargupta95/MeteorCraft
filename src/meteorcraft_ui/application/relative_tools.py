"""Manage relative mappings and the membership used by same-lens calibration."""

from meteor_align.i18n import tr
from copy import deepcopy

from .calibration_actions import _check_current, capture, check_current
from .preparation import PURPOSES, changed_purposes, role_changes
from .session import ProjectError
from ..backend.relative_tools import RelativeBackend, check_dependencies


_FIELDS = ("group_id", "matrix", "metrics", "binding", "manual_points", "calibration",
           "status", "error", "canvas_status", "last_export", "stitch_alignment", "stitch_migration_error",
           "relinked_review", "no_candidates")


def source_for(project, source_id):
    for source in project["sources"]:
        if source["id"] == source_id:
            return source
    raise ProjectError(tr("找不到所选素材。"))


def reference_for(project):
    reference = project.get("reference")
    from meteor_align.project import signature
    from ..backend.preparation import mapping
    selected = mapping(mapping(project.get("meteorcraft_ui")).get("selected_reference"))
    if selected.get("flavor") not in ("external", "desktop_stitch") or not reference or selected.get("image") != reference:
        raise ProjectError(tr("请先在流星处理页选择目标底图。"))
    try:
        current = signature(reference)
    except OSError as error:
        raise ProjectError(tr("共同底图无法读取，请重新选择。")) from error
    if selected.get("image_signature") != current:
        raise ProjectError(tr("共同底图已变化，请重新选择。"))
    return reference


def apply(session, captured, project, signatures=None):
    """Publish relative fields and expire attempts derived from changed group membership."""
    before = {row["id"]: row for row in captured[2]["sources"]}
    changes = {}
    for row in project["sources"]:
        old = before[row["id"]]
        changed = {key for key in _FIELDS if (key in old) != (key in row) or old.get(key) != row.get(key)}
        if changed:
            changes[row["id"]] = (changed, {key: row[key] for key in changed if key in row})
    def external_chart(document):
        return (document.get("meteorcraft_ui", {}).get("selected_reference") or {}).get("external_chart")

    chart = external_chart(project)
    chart_changed = chart is not None and chart != external_chart(captured[2])
    def radiant(document):
        return document.get("meteorcraft_ui", {}).get("meteor_radiant")

    radiant_changed = radiant(project) != radiant(captured[2])
    groups_changed = project.get("groups") != captured[2].get("groups")
    changed_groups = set()
    for row in project["sources"]:
        previous = before[row["id"]].get("group_id") or "ungrouped"
        current = row.get("group_id") or "ungrouped"
        if previous != current:
            changed_groups.update((previous, current))
    affected_members = {row["id"] for row in project["sources"]
                        if (row.get("group_id") or "ungrouped") in changed_groups}
    profile_method = None
    if affected_members:
        batch = session._backend._verified_imports(("batch_solver",))["batch_solver"]
        profile_method = batch.PROFILE_FALLBACK_METHOD

    with session._mutex:
        active = _check_current(session, captured)
        check_dependencies(session._backend, signatures or {})
        if not (changes or groups_changed or chart_changed or radiant_changed):
            return False

        def update(document):
            sources = []
            for row in document["sources"]:
                changed, values = changes.get(row["id"], ((), {}))
                sources.append({**{key: value for key, value in row.items() if key not in changed},
                                **deepcopy(values)})
            result = {**document, "sources": sources}
            if chart_changed:
                metadata = document["meteorcraft_ui"]
                result["meteorcraft_ui"] = {**metadata, "selected_reference": {
                    **metadata["selected_reference"], "external_chart": deepcopy(chart)}}
            if radiant_changed:
                result["meteorcraft_ui"] = {**result["meteorcraft_ui"], "meteor_radiant": deepcopy(radiant(project))}
            if groups_changed:
                result["groups"] = deepcopy(project["groups"])
            journal = document.get("auto_attempts_v2")
            if affected_members and isinstance(journal, dict):
                result["auto_attempts_v2"] = {
                    key: row for key, row in journal.items()
                    if not (isinstance(row, dict) and row.get("method") == profile_method
                            and row.get("id") in affected_members)
                }
            return result

        active.original, active.loaded = update(active.original), update(active.loaded)
        if chart_changed or any("stitch_alignment" in fields for fields, _ in changes.values()):
            active.meteor_token, active.export_token = object(), object()
            active.export_inspection = active.export_delivery = None
        active.changed()
        return True


def set_candidate_selected(session, captured, source_id, candidate_id, selected):
    """The user's own choice; later radiant runs leave it alone."""
    project = deepcopy(captured[2])
    source = source_for(project, source_id)
    candidates = (source.get("stitch_alignment") or {}).get("candidates") or ()
    candidate = next((item for item in candidates if item["id"] == candidate_id), None)
    if candidate is None:
        raise ProjectError(tr("轨迹已变化，请重新打开检查窗口。"))
    if selected:  # the renderer cannot draw an outline that crosses a projection singularity
        from meteor_align.stitch_meteor_layer import projected_regions
        model = source["stitch_alignment"]
        try:
            projected_regions(candidate.get("outline", candidate["source"]), model, model["chart"]["size"])
        except ValueError as error:
            raise ProjectError(str(error)) from error
    candidate.update(decision="accepted" if selected else "rejected", manual=True)
    candidate.pop("auto", None)
    with session.edit():
        apply(session, captured, project, {row[0]: row for row in source.get("binding", [])[1:]})


def _stored_radiant(project, record):
    """The radiant record made on this base. A typed radiant, an antipode pick and ticks do not outlive it."""
    stored = project["meteorcraft_ui"].get("meteor_radiant") or {}
    if stored.get("base") == record["image_signature"]:
        return stored
    if stored.get("user") or stored.get("prefer") or stored.get("ticks"):
        import logging
        logging.getLogger(__name__).info("radiant: base changed, back to automatic (dropped user=%s prefer=%s ticks=%s)",
                                         stored.get("user"), stored.get("prefer"), stored.get("ticks"))
    return {}


def _radiant_frames(session, project, record, identity, deps):
    """(participating meteor sources, those among them aligned to this base); adds their files to `deps`."""
    from meteor_align import stitch_meteor
    backend = RelativeBackend(session._backend)
    participating = [source for source in project["sources"] if session._backend.enabled(source, "meteor")]
    aligned = []
    for source in participating:
        if not identity or not source.get("stitch_alignment") or source.get("status") == "待处理":
            continue
        try:
            binding = backend.project.binding(source["path"], record["image"])
        except (ValueError, OSError):
            continue
        if stitch_meteor.current_alignment(source, binding, identity):
            aligned.append(source)
            for signed in binding[1:]:
                deps.setdefault(signed[0], signed)
    return participating, aligned


def _select_by_radiant(session, project, record, chart, identity, deps):
    """Auto-select over every frame aligned to this base, not only the group just solved."""
    from meteor_align import meteor_radiant, target_sky
    participating, aligned = _radiant_frames(session, project, record, identity, deps)
    try:
        mask = target_sky.load_mask(project)
    except (ValueError, KeyError, TypeError, OSError):
        mask = None  # not generated yet: an unmeasured direction then shows both radiant and antipode
    previous = _stored_radiant(project, record)
    result = meteor_radiant.select(aligned, participating, chart, mask,
                                   user=previous.get("user"), prefer=previous.get("prefer"),
                                   ticks=previous.get("ticks"))
    result["base"] = record["image_signature"]
    project["meteorcraft_ui"]["meteor_radiant"] = result


def set_radiant(session, captured, changes):
    """Reselect with the user's radiant choice, without aligning again. Returns (project, deps) for apply.

    `changes` replaces "user" (a typed [RA, Dec]; None returns to automatic) or "prefer" (the antipode pick).
    """
    from meteor_align import stitch_meteor
    project = deepcopy(captured[2])
    record = project["meteorcraft_ui"]["selected_reference"]
    chart, _, geometry_deps = stitch_meteor.geometry(record)
    identity = stitch_meteor.base_identity(record, chart, geometry_deps)
    import logging
    logging.getLogger(__name__).info("radiant: the user chose %s", changes)
    stored = {**_stored_radiant(project, record), **changes, "base": record["image_signature"]}
    if changes.get("user") and stored.get("ticks"):  # "select by this radiant" must not meet an old untick
        from meteor_align.meteor_radiant import set_tick
        stored["ticks"] = set_tick(stored["ticks"], changes["user"], None)
    project["meteorcraft_ui"]["meteor_radiant"] = stored
    deps = {signed[0]: signed for signed in (record["image_signature"], *geometry_deps)}
    _select_by_radiant(session, project, record, chart, identity, deps)
    return project, deps


def set_radiant_tick(session, captured, index, ticked):
    """Select or drop one listed radiant's members, without solving again."""
    from meteor_align import meteor_radiant, stitch_meteor
    project = deepcopy(captured[2])
    record = project["meteorcraft_ui"]["selected_reference"]
    stored = _stored_radiant(project, record)
    if not 0 <= index < len(stored.get("radiants") or ()):
        raise ProjectError(tr("轨迹已变化，请重新打开检查窗口。"))
    chart, _, geometry_deps = stitch_meteor.geometry(record)
    identity = stitch_meteor.base_identity(record, chart, geometry_deps)
    deps = {signed[0]: signed for signed in (record["image_signature"], *geometry_deps)}
    _, aligned = _radiant_frames(session, project, record, identity, deps)
    row = stored["radiants"][index]
    stored["ticks"] = meteor_radiant.set_tick(stored.get("ticks"), (row["ra_deg"], row["dec_deg"]), ticked)
    meteor_radiant.apply_ticks(stored)
    meteor_radiant.decide([(source["stitch_alignment"], item) for source in aligned
                           for item in source["stitch_alignment"].get("candidates") or ()], stored, chart)
    with session.edit():
        apply(session, captured, project, deps)


def group_edit(session, captured, group_id, values):
    backend = RelativeBackend(session._backend)
    project = deepcopy(captured[2])
    if group_id is None:
        backend.groups.create_group(project, **{key: values[key] for key in ("name", "camera", "lens", "position")})
    else:
        backend.groups.update_group(project, group_id, values)
    return apply(session, captured, project)


def move(session, captured, source_ids, group_id):
    project = deepcopy(captured[2])
    backend = RelativeBackend(session._backend)
    backend.groups.move_sources(project, source_ids, group_id)
    return apply(session, captured, project)


def _batch_material_changes(session, captured, source_ids, changes_for, affected_purposes):
    ids = set(source_ids)
    if not ids:
        return 0
    with session._mutex:
        active = _check_current(session, captured)
        if ids - {row["id"] for row in active.loaded["sources"]}:
            raise ProjectError(tr("所选素材已变化，请重新选择。"))
        updates = {}
        stale = set()
        for row in active.loaded["sources"]:
            if row["id"] not in ids:
                continue
            changes = changes_for(row)
            updated = {**row, **changes}
            if updated != row:
                stale.update(affected_purposes(row, updated))
                updates[row["id"]] = changes

        if updates:
            def replace(document):
                return {**document, "sources": [{**row, **updates.get(row["id"], {})}
                                                for row in document["sources"]]}

            session._apply_material_action(active, replace(active.original), replace(active.loaded), stale, updates)
        return len(updates)


def set_material_usages(session, captured, source_ids, usage):
    """Change the selected rows together using the single-material participation rules."""
    if usage not in (*PURPOSES, "both"):
        raise ProjectError(tr("无法识别素材用途。"))
    backend = session._backend

    def changes_for(row):
        changes = {"usage": usage}
        for purpose in PURPOSES:
            if backend.belongs(changes, purpose) and not backend.belongs(row, purpose):
                enabled = f"{purpose}_enabled"
                changes[enabled] = (True if row.get("usage") in PURPOSES
                                    else row.get(enabled, row.get("enabled", True)))
        return changes

    def affected(before, after):
        return {purpose for purpose in PURPOSES
                if bool(backend.enabled(before, purpose)) != bool(backend.enabled(after, purpose))}

    return _batch_material_changes(session, captured, source_ids, changes_for, affected)


def set_material_roles(session, captured, source_ids, role):
    if role not in ("sky", "mixed", "ground", "unclassified"):
        raise ProjectError(tr("无法识别素材分类。"))
    backend = session._backend
    return _batch_material_changes(session, captured, source_ids,
                                   lambda row: role_changes(row, role, backend.signature),
                                   lambda before, after: changed_purposes(before, after, backend))


def manual_result(session, captured, source_id, binding, points, sizes):
    backend = RelativeBackend(session._backend)
    project = deepcopy(captured[2])
    source = source_for(project, source_id)
    reference = reference_for(project)
    current = backend.project.binding(source["path"], reference)
    if current != binding:
        raise ValueError(tr("素材或底图已变化，请重新打开人工匹配。"))
    record = project.get("meteorcraft_ui", {}).get("selected_reference", {})
    if record.get("flavor") == "desktop_stitch" or record.get("external_chart"):
        from meteor_align.stitch_meteor import base_identity, current_alignment, geometry, manual_fit
        chart, _, deps = geometry(record)
        identity = base_identity(record, chart, deps)
        model, metrics = manual_fit(*points, sizes[0], chart)
        previous = source.get("stitch_alignment", {})
        repair = bool(source.get("stitch_migration_error"))
        if repair and source.get("binding", [None, None])[1] != binding[1]:
            raise ProjectError(tr("原片已变化，无法直接沿用原片选区。"))
        if source.get("relinked_review"):
            model["candidates"] = _restore_review(source, model, backend.project.signature)
        elif isinstance(previous.get("candidates"), list) and (repair or current_alignment(source, binding, identity)):
            from meteor_align.stitch_meteor import forward
            import numpy as np
            model["candidates"] = []
            for item in previous["candidates"]:
                outline = forward(item.get("outline",item["source"]),model)
                if repair and item.get("decision") == "accepted":
                    from meteor_align.stitch_meteor_layer import projected_box
                    projected_box(item.get("outline", item["source"]), model, chart["size"])
                if repair or np.isfinite(outline).all():
                    model["candidates"].append({**item, "target":outline.tolist() if np.isfinite(outline).all() else [],
                                                "decision":item.get("decision","pending") if repair else "pending",
                                                "local_status":tr("人工定位后待核对")})
        backend.groups.invalidate(source)
        source.pop("stitch_migration_error", None)
        source.update(stitch_alignment=model, metrics=metrics, binding=binding,
                      status=tr("人工星点已核对"), manual_points=dict(binding=binding, pairs=points),
                      calibration=dict(mode="stitch_manual"))
        model.update(geometry_signature=deps[0], base_identity=identity)
        return apply(session, captured, project, {row[0]: row for row in [*deps, *binding[1:]]})
    matrix, metrics = backend.manual.fit_manual(*points, *sizes)
    result = dict(matrix=matrix.tolist(), metrics=metrics, binding=binding,
                  points=dict(binding=binding, pairs=points))
    backend.manual.apply_manual(project, source_id, result)
    return apply(session, captured, project, {row[0]: row for row in binding[1:]})


def restore_automatic(session, captured, source_id):
    project = deepcopy(captured[2])
    backend = RelativeBackend(session._backend)
    backend.manual.clear_manual(project, source_id)
    return apply(session, captured, project)


def _restore_review(source, model, signature):
    import numpy as np
    from meteor_align.stitch_meteor import forward
    from meteor_align.stitch_meteor_layer import projected_regions
    from .manual import stitched_candidates

    saved = source["relinked_review"]
    if saved["signature"] != signature(source["path"]):
        raise ValueError(tr("重关联后的原照片已变化，请重新核对。"))
    rows = []
    for item in saved["candidates"]:
        polygon = item.get("outline", item["source"])
        target = forward(polygon, model)
        points = target.tolist() if np.isfinite(target).all() else []
        decision = item.get("decision", "pending")
        if decision == "accepted":
            try:
                boxes, _ = projected_regions(polygon, model, model["chart"]["size"])
                if not boxes:
                    decision = "pending"
                    points = []
            except ValueError:
                decision = "pending"
        rows.append({**item, "target": points, "decision": decision,
                     "local_status": tr("重关联后请核对落点") if points else tr("超出投影范围")})
    result = stitched_candidates({**model, "candidates": rows}, source.get("polygons", []))
    source.pop("relinked_review")
    return result


def _inspect_kept(source, candidates):
    """Candidates saved before trails were checked for smears and blinking are checked once, here."""
    pending = [item for item in candidates if "smear" not in item and not item["id"].startswith("manual:")]
    if not pending:
        return
    from meteor_align import meteor_filter
    from meteor_align.detail_cache import read_pixels
    from tifffile import TiffFileError
    try:
        raw = read_pixels(source["path"])
    except (ValueError, OSError, TiffFileError):  # best effort: an unreadable photo must not stop alignment
        return
    for item in pending:
        item.update(meteor_filter.inspect(raw, item.get("outline", item["source"])))


def _skippable(source):
    """A frame the detector finds no streak in needs no alignment, unless the user drew or aligned it by hand."""
    return not (source.get("polygons") or source.get("relinked_review")
                or source.get("calibration", {}).get("mode") == "stitch_manual")


def _detect_for_stitch(source, model, reference, cancelled, signature, fresh=None, found=None):
    from meteor_align import stitch_meteor
    from meteor_align.meteor_detect import covered_by_selection
    from .manual import check_selection_signature, stitched_candidates

    if source.get("relinked_review"):
        return _restore_review(source, model, signature)
    if fresh is None:
        fresh = stitch_meteor.locate_candidates(source["path"], model, reference, cancelled, found)
    polygons = source.get("polygons")
    if not polygons:
        return fresh
    try:
        check_selection_signature(source, signature)
        manual = stitched_candidates({**model, "candidates": []}, polygons)
    except (ValueError, OSError):
        # Obsolete manual coordinates remain editable on the source.
        return fresh
    return [item for item in fresh if not any(
        covered_by_selection(item["source"], polygon) for polygon in polygons)] + manual


def _parallel_alignments(sources, ids, record, backend, identity, cancelled, report, force=None):
    """Align the remaining frames against the verified external chart in worker processes.

    Mirrors the serial loop's skips so only frames that need a fresh solve are sent. Returns
    {source id: (value, reason)}; empty when a pool is not worth starting or fails (then serial).
    """
    import logging
    from meteor_align import meteor_detect, parallel_align, performance, stitch_meteor
    jobs = []
    for source in sources:
        if source["id"] not in ids or source.get("stitch_migration_error"):
            continue
        try:
            binding = backend.project.binding(source["path"], record["image"])
        except (ValueError, OSError):
            continue
        mode = source.get("calibration", {}).get("mode")
        if (identity and mode in ("stitch_manual", "stitch_spherical")
                and stitch_meteor.current_alignment(source, binding, identity)):
            continue
        if source["id"] != force and _skippable(source) and meteor_detect.is_clear(source):
            continue  # the loop keeps its mark without a solve
        jobs.append((source["id"], source["path"], record, _skippable(source) and source["id"] != force))
    processes = performance.workers(parallel_align.JOB_BYTES, limit=len(jobs))
    if processes < 2 or len(jobs) < 2:
        return {}
    message = lambda count: tr("并行定位流星照片 {v0}/{v1}", v0=count, v1=len(jobs))
    report(message(0))
    try:
        return parallel_align.align(jobs, processes, lambda: stitch_meteor.check(cancelled),
                                    lambda count: report(message(count), pooled=count))
    except parallel_align.PoolFailed as error:
        logging.getLogger(__name__).warning(tr("并行定位流星照片失败，改为逐帧定位：%s"), error)
        return {}


def solve(session, captured, group_id, cancelled, progress=None, *, processed_ids=None, counted=None, force=None):
    """`force` is a frame to align although the detector finds no streak in it, so a missed meteor can be drawn."""
    from meteor_align.project import spherical_reference
    project = deepcopy(captured[2])
    reference_for(project)
    ids = {source["id"] for source in project["sources"]
           if session._backend.enabled(source, "meteor")
           and (group_id is None or source.get("group_id", "ungrouped") == group_id)}
    if not ids:
        raise ProjectError(tr("当前范围没有启用流星用途的素材。"))
    record = project.get("meteorcraft_ui", {}).get("selected_reference", {})
    # A group with an explicitly chosen anchor can still use the relative editing
    # tools before an absolute chart exists. The meteor page aligns all frames.
    relative_group = (record.get("flavor") == "external" and not record.get("external_chart")
                      and any(row["id"] == group_id and row.get("anchor_id") for row in project.get("groups", [])))
    if spherical_reference(project) and not relative_group:
        from meteor_align import meteor_detect, stitch_meteor
        backend = RelativeBackend(session._backend)
        external = record.get("flavor") == "external"
        if external:
            from meteor_align import external_panorama
            chart = external_panorama.verified_chart(record)
            geometry_deps = [record["image_signature"]]
        else:
            chart, _, geometry_deps = stitch_meteor.geometry(record)
        identity = stitch_meteor.base_identity(record, chart, geometry_deps) if chart else None
        deps = {sig[0]: sig for sig in [record["image_signature"], *geometry_deps]}
        prepared = None
        aligned = None  # frames aligned in worker processes once the external chart is verified
        outcomes = []
        unfit = 0  # frames that could not place the panorama; each search costs minutes
        def report(message, stage=0, pooled=0):
            # pooled: frames already finished by worker processes, ahead of the outcome list
            if counted:
                counted(message, 2 * (len(outcomes) + pooled) + stage, 2 * len(ids))
            elif progress:
                progress(message)

        report(tr("准备流星照片"))
        if external and chart is None:
            found = external_panorama.camera_chart(
                record, [row["path"] for row in project["sources"] if row["id"] in ids],
                cancelled, report)
            if found:
                chart = record["external_chart"] = found
                identity = stitch_meteor.base_identity(record, chart, geometry_deps)
        if external and chart:
            # only frames still to be solved need a lens; apply() saves the chart alone, so these are not stored
            rows = [row for row in project["sources"] if row["id"] in ids]
            record["camera_lenses"] = external_panorama.other_lenses(chart, [row["path"] for row in rows], [
                row["path"] for row in rows if not (
                    isinstance((row.get("stitch_alignment") or {}).get("candidates"), list)
                    and row["stitch_alignment"].get("base_identity") == identity)], cancelled, report)
        for position, source in enumerate(project["sources"]):
            if source["id"] not in ids:
                continue
            stitch_meteor.check(cancelled)
            name = source["id"]
            if source.get("stitch_migration_error"):
                outcomes.append((name, tr("待复查 · 请补选同名星")))
                continue
            try:
                binding = backend.project.binding(source["path"], record["image"])
            except (ValueError, OSError) as error:
                backend.groups.invalidate(source)
                source.update(status="待处理", error=str(error))
                if processed_ids is not None:
                    processed_ids.append(name)
                outcomes.append((name, tr("待处理 · ") + str(error)))
                continue
            for signed in binding[1:]:
                if deps.setdefault(signed[0], signed) != signed:
                    raise InterruptedError(tr("星点对齐期间输入发生变化，请重新计算。"))
            mode = source.get("calibration", {}).get("mode")
            if (identity and mode in ("stitch_manual", "stitch_spherical")
                    and stitch_meteor.current_alignment(source, binding, identity)):
                label = tr("人工") if mode == "stitch_manual" else tr("自动")
                model = source["stitch_alignment"]
                if not isinstance(model.get("candidates"), list):
                    if processed_ids is not None:
                        processed_ids.append(name)
                    report(tr("核对轨迹候选 · {name}", name=name), 1)
                    try:
                        model["candidates"] = _detect_for_stitch(source, model, record["image"], cancelled,
                                                                backend.project.signature)
                    except InterruptedError:
                        raise
                    except (ValueError, OSError) as error:
                        source.update(status="待处理", error=str(error))
                        outcomes.append((name, tr("待处理 · ") + str(error)))
                        continue
                    source.pop("error", None)
                    source["status"] = tr("人工星点已核对") if mode == "stitch_manual" else tr("星点已核对")
                else:
                    _inspect_kept(source, model["candidates"])
                outcomes.append((name, tr("保留已核对的{label}球面定位", label=label)))
                continue
            if processed_ids is not None:
                processed_ids.append(name)
            if not external and prepared is None:
                prepared = stitch_meteor.prepare(record, cancelled, report)
            if external and aligned is None and external_panorama.verified_chart(record):
                aligned = _parallel_alignments(project["sources"][position:], ids, record, backend, identity,
                                               cancelled, report, force)
            report(tr("与外部全景核对星场 · {name}", name=name) if external else tr("按拼接几何定位 · {name}", name=name))
            try:
                previous, previous_binding = source.get("stitch_alignment"), source.get("binding")
                backend.groups.invalidate(source)
                fresh = found = None
                if external and _skippable(source) and name != force and name not in (aligned or {}):
                    clear = meteor_detect.is_clear(source)
                    if not clear:
                        found = meteor_detect.detect(source["path"])
                        clear = not found["candidates"]
                        if clear:
                            source["no_candidates"] = meteor_detect.clear_mark(found)
                    if clear:
                        outcomes.append((name, tr("无流星候选 · 无需对齐")))
                        continue
                source.pop("no_candidates", None)
                if external and name in (aligned or {}):
                    value, reason = aligned[name]
                    if value is None:
                        raise ValueError(reason)
                    if isinstance(value, dict):  # a worker found no streaks, so it did not align the frame
                        source.update(value)
                        outcomes.append((name, tr("无流星候选 · 无需对齐")))
                        continue
                    model, metrics, fresh = value  # aligned against the chart already on the record
                elif external:
                    if unfit >= 3 and not external_panorama.verified_chart(record):
                        raise ValueError(tr("已有 3 张照片无法在这张外部全景上定位投影，本张已跳过。"))
                    model, metrics, chart = external_panorama.solve(source["path"], record, cancelled, report)
                    record["external_chart"] = chart
                    identity = stitch_meteor.base_identity(record, chart, geometry_deps)
                else:
                    model, metrics = stitch_meteor.solve(source["path"], prepared, cancelled)
                report(tr("核对轨迹候选 · {name}", name=name), 1)
                model["candidates"] = _detect_for_stitch(source, model, record["image"], cancelled,
                                                        backend.project.signature, fresh, found or None)
                from meteor_align.meteor_radiant import carry_decisions
                carry_decisions(previous, previous_binding, model, binding)
                model.update(geometry_signature=geometry_deps[0], base_identity=identity)
                source.update(stitch_alignment=model, metrics=metrics, binding=binding,
                              calibration=dict(mode="stitch_spherical"), status=tr("星点已核对"))
                outcomes.append((name, tr("{v0} 颗留出星，P95 {v1:.2f} px", v0=metrics['holdout_stars'], v1=metrics['holdout_p95_px'])))
            except InterruptedError:
                raise
            except (ValueError, OSError) as error:
                backend.groups.invalidate(source)
                if external and isinstance(error, external_panorama.NoProjection):
                    unfit += 1
                if stitch_meteor.is_base_frame(source, record):  # its trails are already in the base
                    source.pop("error", None)
                    outcomes.append((name, tr("即底图本身 · 无需对齐")))
                    continue
                source.update(status="待处理", error=str(error))
                outcomes.append((name, tr("待处理 · ") + str(error)))
        stitch_meteor.check(cancelled)
        report(tr("计算流星辐射点"))
        _select_by_radiant(session, project, record, chart, identity, deps)
        report(tr("照片检查完成"))
        import logging
        log = logging.getLogger(__name__)
        for name, outcome in outcomes:  # one line per frame: aligned (holdout stars, P95), kept, or the reason
            log.info("align %s: %s", name, outcome)
        return project, deps, outcomes
    return RelativeBackend(session._backend).solve(project, ids, cancelled, progress)


def preview(session, captured, source_id, mode, cancelled, progress=None):
    project = captured[2]
    reference_for(project)
    if mode == "all":
        sources = [row for row in project["sources"] if session._backend.enabled(row, "meteor") and row.get("polygons")]
    elif mode in ("overlay", "selection"):
        sources = [source_for(project, source_id)]
        if mode == "selection" and not sources[0].get("polygons"):
            raise ProjectError(tr("当前素材没有手工选区。"))
    else:
        raise ProjectError(tr("无法识别相对预览方式。"))
    if not sources:
        raise ProjectError(tr("没有启用流星用途且带手工选区的素材。"))
    return RelativeBackend(session._backend).preview(project, sources, mode, cancelled, progress)


def inspect(session, captured, cancelled, progress=None):
    project = captured[2]
    reference_for(project)
    backend = RelativeBackend(session._backend)
    rows = [source for source in project["sources"]
            if session._backend.enabled(source, "meteor") and source.get("polygons")]
    if not rows:
        raise ProjectError(tr("没有启用流星用途且带手工选区的素材。请先在流星处理页圈选。"))
    return backend.inspect(project, rows, cancelled, progress)


def export(session, captured, inspected, destination, mode, allow_clip, cancelled, progress=None):
    return RelativeBackend(session._backend).export(
        inspected, destination, mode, allow_clip, lambda: check_current(session, captured), cancelled, progress,
    )
