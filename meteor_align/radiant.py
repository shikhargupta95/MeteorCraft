"""Shower radiant from meteor trails on the sky (ICRS unit rays). Pure numpy, no image access.

A meteor of a shower travels along a great circle that, extended backwards, passes through the
radiant. Each trail gives the plane of its great circle; the radiant is the direction closest to
the most planes. Satellites and other objects crossing several frames are merged into one vote, so
they cannot outvote real meteors, and the result is tested against randomised trails.
"""
import numpy as np

SIDEREAL = 2 * np.pi / 86164.0905  # rad/s, as stitch_meteor's sequence seed
MIN_INLIERS = 5
MIN_SPREAD = np.deg2rad(10)
MAX_RADIANTS = 6


def _unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _angle(a, b):
    return np.arctan2(np.linalg.norm(np.cross(a, b), axis=-1), np.sum(a * b, axis=-1))


def tolerance(sigma):
    """Inlier half-width around a trail's great circle: max(1 deg, min(3 sigma, 3 deg))."""
    return np.maximum(np.deg2rad(1), np.minimum(3 * np.asarray(sigma, dtype=float), np.deg2rad(3)))


SPREAD = np.deg2rad(3.5)  # a shower's radiant is not a point: its members scatter by a few degrees on the sky


def membership(sigma):
    """Radiant membership half-width: the trail's own error (3 sigma, at most 3 deg) and the shower's spread.
    The radiant's position is still fitted from trails within `tolerance`; this only decides who belongs."""
    return np.hypot(np.minimum(3 * np.asarray(sigma, dtype=float), np.deg2rad(3)), SPREAD)


def _members(radiant, normal, first, last, known, sigma, groups):
    wide = np.array([membership(sigma[g]).min() for g in groups])
    return (np.abs(normal @ radiant) <= np.sin(wide)) & _behind(radiant, first, last, known)


def star_trail(start, end, exposure, direction=np.deg2rad(3), share=.2):
    """True when a trail moves along right ascension at the sidereal rate (a star, not a meteor)."""
    start, end = _unit(start), _unit(end)
    middle = _unit(start + end)
    east = np.cross([0., 0., 1.], middle)
    if np.linalg.norm(east) < 1e-9 or not exposure or exposure <= 0:
        return False
    motion = end - start
    motion -= middle * (motion @ middle)
    off = np.arccos(min(1., abs(_unit(motion) @ _unit(east))))
    expected = SIDEREAL * exposure * np.sqrt(max(0., 1 - middle[2] ** 2))
    return bool(off <= direction and expected > 0 and abs(_angle(start, end) / expected - 1) <= share)


def merge_tracks(starts, ends, frames, sigma, gap=np.deg2rad(2)):
    """Group trails that are one object seen in several frames: same great circle, adjacent frames,
    and continuing each other. Returns a list of index arrays."""
    count = len(starts)
    normals = _unit(np.cross(starts, ends))
    parent = list(range(count))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    tol = tolerance(sigma)
    for i in range(count):
        for j in range(i + 1, count):
            if frames is None or abs(frames[i] - frames[j]) > 1:
                continue
            # angle between the two planes, whichever way their normals point
            same_plane = np.arcsin(min(1., np.linalg.norm(np.cross(normals[i], normals[j])))) <= max(tol[i], tol[j])
            ends_i, ends_j = np.array([starts[i], ends[i]]), np.array([starts[j], ends[j]])
            close = _angle(ends_i[:, None], ends_j[None]).min() <= gap
            if same_plane and close:
                parent[root(i)] = root(j)
    groups = {}
    for i in range(count):
        groups.setdefault(root(i), []).append(i)
    return [np.array(sorted(g)) for g in groups.values()]


def _votes(starts, ends, sigma, directed, frames, groups):
    """One vote per group: its plane, tolerance, direction and outermost endpoints."""
    normal, tol, first, last, known = [], [], [], [], []
    for group in groups:
        points = np.concatenate([starts[group], ends[group]])
        if len(group) == 1:
            n = np.cross(starts[group[0]], ends[group[0]])
        else:
            n = np.linalg.eigh(points.T @ points)[1][:, 0]
            if n @ np.cross(starts[group[0]], ends[group[0]]) < 0:
                n = -n
        order = group[np.argsort(frames[group])] if frames is not None else group
        normal.append(_unit(n))
        tol.append(tolerance(sigma[group]).min())
        first.append(starts[order[0]])
        last.append(ends[order[-1]])
        known.append(bool(np.all(directed[group])))
    return np.array(normal), np.array(tol), np.array(first), np.array(last), np.array(known)


def _behind(radiant, first, last, known):
    """The radiant must lie outside each trail's arc, and before its start when the direction is known."""
    to_start, to_end = _angle(radiant, first), _angle(radiant, last)
    arc = _angle(first, last)
    outside = to_start + to_end > arc + 1e-6
    return outside & (~known | (to_start < to_end))


def _ransac(normal, tol, first, last, known, rng, samples):
    """Best radiant hypothesis: (direction, inlier mask) or (None, None)."""
    count = len(normal)
    if count < 2:
        return None, None
    i, j = rng.integers(0, count, (2, samples))
    keep = i != j
    cross = np.cross(normal[i[keep]], normal[j[keep]])
    size = np.linalg.norm(cross, axis=1)
    cross = cross[size > np.sin(np.deg2rad(2))] / size[size > np.sin(np.deg2rad(2)), None]  # skip near-parallel pairs
    if not len(cross):
        return None, None
    candidates = np.concatenate([cross, -cross])
    near = np.abs(candidates @ normal.T) <= np.sin(tol)
    best, best_mask, best_score = None, None, -1
    scores = near.sum(1)
    for k in np.argsort(-scores)[:64]:  # check direction only for the strongest hypotheses
        mask = near[k] & _behind(candidates[k], first, last, known)
        score = mask.sum()
        if score > best_score:
            best, best_mask, best_score = candidates[k], mask, score
    return best, best_mask


def _refine(radiant, normal, tol, first, last, known, weight, rounds=3):
    """Weighted least squares on the inlier planes: minimise sum w (n . r)^2 (smallest eigenvector)."""
    mask = None
    for _ in range(rounds):
        mask = (np.abs(normal @ radiant) <= np.sin(tol)) & _behind(radiant, first, last, known)
        if mask.sum() < 2:
            break
        n, w = normal[mask], weight[mask]
        refined = np.linalg.eigh((n * w[:, None]).T @ n)[1][:, 0]
        radiant = refined if refined @ radiant >= 0 else -refined
    return radiant, mask


def _uncertainty(radiant, normal, weight):
    """1-sigma axes (rad) of the radiant from the weighted fit, scaled by the reduced chi-square."""
    helper = np.array([0., 0., 1.]) if abs(radiant[2]) < .9 else np.array([1., 0., 0.])
    e1 = _unit(np.cross(radiant, helper))
    e2 = np.cross(radiant, e1)
    tangent = np.column_stack([normal @ e1, normal @ e2])
    information = (tangent * weight[:, None]).T @ tangent
    dof = max(1, len(normal) - 2)
    scale = max(1., float(np.sum(weight * (normal @ radiant) ** 2)) / dof)
    try:
        return np.sqrt(np.sort(np.linalg.eigvalsh(np.linalg.inv(information) * scale))[::-1])
    except np.linalg.LinAlgError:
        return np.array([np.inf, np.inf])


def _spread(normal):
    """Largest angle between any two inlier planes (the best-separated pair)."""
    cosine = np.abs(normal @ normal.T)
    return float(np.arccos(np.clip(cosine.min(), 0, 1)))


def _randomised(starts, ends, rng):
    """Each trail rotated by a random angle about its own midpoint: same lengths and sky positions, no radiant."""
    middle = _unit(starts + ends)
    theta = rng.uniform(0, 2 * np.pi, len(starts))[:, None]

    def turn(v):
        return (v * np.cos(theta) + np.cross(middle, v) * np.sin(theta)
                + middle * np.sum(middle * v, axis=1, keepdims=True) * (1 - np.cos(theta)))
    return turn(starts), turn(ends)


def solve(trails, *, samples=2000, randomised=200, seed=0, direction=None):
    """trails: [{id, start (3,), end (3,), sigma (rad), frame (int, optional), directed (bool, optional),
    exposure (s, optional)}] with start and end as ICRS unit rays.

    Returns a dict. radiant is None when there is none, with `reason` (English, for logs) and a `code` with
    its numbers for the UI. Otherwise: radiant (unit
    vector), ra_deg, dec_deg, sigma_deg (major, minor), inliers (trail ids, merged groups expanded),
    residual_deg (per inlier trail), spread_deg, significance (observed, p99), direction_measured,
    antipode (the other intersection, offered when the direction was not measured), star_trails,
    merged (lists of ids voting once), and others: the further radiants, each solved and tested on the
    trails no earlier one took (same keys, strongest first), so a trail belongs to one radiant at most.

    A given `direction` (ICRS unit ray) is taken as the radiant as it is: no search, refinement or
    significance test, only the same membership test, and only radiant and inliers (plus others) are returned.
    """
    if not trails:
        return dict(radiant=None, reason="no trails", code="empty", star_trails=[], merged=[], others=[])
    ids = [t["id"] for t in trails]
    starts = _unit([t["start"] for t in trails])
    ends = _unit([t["end"] for t in trails])
    sigma = np.array([float(t.get("sigma", np.deg2rad(.2))) for t in trails])
    directed = np.array([bool(t.get("directed", False)) for t in trails])
    frames = np.array([t["frame"] for t in trails]) if all("frame" in t for t in trails) else None
    stars = np.array([star_trail(s, e, t.get("exposure")) for s, e, t in zip(starts, ends, trails)])
    usable = np.flatnonzero(~stars)
    rng = np.random.default_rng(seed)
    groups = [usable[g] for g in merge_tracks(starts[usable], ends[usable],
                                              None if frames is None else frames[usable], sigma[usable])]
    result = _solve_groups(ids, starts, ends, sigma, directed, frames, groups, rng, samples, randomised)
    if direction is not None:  # solved first all the same: it leaves rng where the other radiants expect it
        result = _at(direction, ids, starts, ends, sigma, directed, frames, groups)
    result.update(star_trails=[ids[i] for i in np.flatnonzero(stars)],
                  merged=[[ids[i] for i in g] for g in groups if len(g) > 1])
    result["others"] = []
    taken, rest = set(), groups
    found = result
    while found["radiant"] is not None and len(result["others"]) < MAX_RADIANTS - 1:
        taken.update(found["inliers"])
        rest = [g for g in rest if not taken.intersection(ids[i] for i in g)]
        found = _solve_groups(ids, starts, ends, sigma, directed, frames, rest, rng, samples, randomised)
        if found["radiant"] is not None:
            result["others"].append(found)
    return result


def _at(direction, ids, starts, ends, sigma, directed, frames, groups):
    """Membership of a given radiant, by the test a solved one passes."""
    radiant = _unit(direction)
    inliers = []
    if groups:
        normal, tol, first, last, known = _votes(starts, ends, sigma, directed, frames, groups)
        mask = _members(radiant, normal, first, last, known, sigma, groups)
        inliers = [ids[i] for g in np.flatnonzero(mask) for i in groups[g]]
    return dict(radiant=radiant.tolist(), inliers=inliers)


def _solve_groups(ids, starts, ends, sigma, directed, frames, groups, rng, samples, randomised):
    if len(groups) < MIN_INLIERS:
        return dict(radiant=None, reason=f"only {len(groups)} independent trails; a radiant needs {MIN_INLIERS}",
                    code="few", count=len(groups))
    normal, tol, first, last, known = _votes(starts, ends, sigma, directed, frames, groups)
    weight = 1 / np.array([sigma[g].min() for g in groups]) ** 2
    guess, mask = _ransac(normal, tol, first, last, known, rng, samples)
    if guess is None:
        return dict(radiant=None, reason="the trails' great circles do not cross", code="crossing")
    radiant, mask = _refine(guess, normal, tol, first, last, known, weight)
    observed = int(mask.sum())
    if observed < MIN_INLIERS:
        return dict(radiant=None, reason=f"the best radiant has {observed} trails; {MIN_INLIERS} needed",
                    code="members", count=observed)
    spread = _spread(normal[mask])
    if spread < MIN_SPREAD:
        return dict(radiant=None, reason=f"the agreeing trails are nearly parallel ({np.degrees(spread):.1f} deg apart)",
                    code="parallel", angle=float(np.degrees(spread)))
    counts = []
    singles = np.array([g[0] for g in groups])  # one representative per vote keeps the test fair
    for _ in range(randomised):
        s, e = _randomised(starts[singles], ends[singles], rng)
        n, t, f, l, k = _votes(s, e, sigma[singles], directed[singles], None, [np.array([i]) for i in range(len(s))])
        _, m = _ransac(n, t, f, l, k, rng, max(200, samples // 4))
        counts.append(0 if m is None else int(m.sum()))
    p99 = float(np.percentile(counts, 99)) if counts else 0.
    if observed <= p99:
        return dict(radiant=None, reason=f"{observed} agreeing trails is within chance (99th percentile {p99:.0f})",
                    code="chance",
                    significance=dict(observed=observed, p99=p99))
    members = np.concatenate([groups[i] for i in np.flatnonzero(mask)])
    measured = bool(known[mask].any())
    if not measured and np.sum(_unit(starts[members] + ends[members]) @ radiant) < 0:
        # Without a measured direction both intersections fit the planes equally. Meteors appear within
        # tens of degrees of their radiant, so it is the end on the trails' side, not the far one.
        radiant = -radiant
    a, b = _uncertainty(radiant, normal[mask], weight[mask])
    members = np.concatenate([groups[i] for i in np.flatnonzero(mask | _members(radiant, normal, first, last, known, sigma, groups))])
    residual = {ids[i]: float(np.degrees(abs(np.arcsin(np.clip(_unit(np.cross(starts[i], ends[i])) @ radiant, -1, 1)))))
                for i in members}
    return dict(radiant=radiant.tolist(), ra_deg=float(np.degrees(np.arctan2(radiant[1], radiant[0])) % 360),
                dec_deg=float(np.degrees(np.arcsin(np.clip(radiant[2], -1, 1)))),
                sigma_deg=(float(np.degrees(a)), float(np.degrees(b))), inliers=[ids[i] for i in members],
                residual_deg=residual, spread_deg=float(np.degrees(spread)),
                significance=dict(observed=observed, p99=p99), direction_measured=measured,
                antipode=None if measured else (-radiant).tolist())
