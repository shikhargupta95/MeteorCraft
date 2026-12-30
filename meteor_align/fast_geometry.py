"""Camera rotations and one shared lens, solved from control points in seconds.

autooptimiser rebuilds every residual for every unknown, on one core. A control point only depends on its two
photos and the lens, so large sets are solved here instead, in the same PTO form autooptimiser -a writes.
"""
import json
import re
from pathlib import Path

import numpy as np

from . import storage
from .project import save_project

# Below this (control points x photos) Hugin needs well under a minute, so small projects stay on its path.
_MINIMUM_WORK = 1_000_000
# shortcut: always v b d e, which is what autooptimiser -a chose on the measured set; it may add a and c elsewhere.
_LENS = (0, 2, 4, 5)  # indices into v a b c d e
_WORST_RMS = 10.  # panorama units on Hugin's 3000 px canvas (about 1 degree); measured sets give 3-4


def disabled():
    """True when the user turned this solver off, leaving every solve to Hugin."""
    try:
        return json.loads((storage.settings_home() / 'fast-solver.json').read_text('utf-8')).get('disabled') is True
    except (OSError, ValueError, AttributeError):
        return False


def set_disabled(value):
    save_project(storage.settings_home() / 'fast-solver.json', {'disabled': bool(value)})


def _value(row, key):
    found = re.search(rf' {key}([-\d.eE+]+)(?= |$)', row)
    return float(found.group(1)) if found else None


def _read(project):
    """Rows, image row indices, size, poses, lens, point pairs, coordinates and canvas scale; None if unsupported."""
    rows = Path(project).read_bytes().decode('utf-8', 'surrogateescape').splitlines()
    images = [i for i, row in enumerate(rows) if row.startswith('i ')]
    points = []
    for row in rows:
        if row.startswith('c '):
            match = re.match(r'c n(\d+) N(\d+) x(\S+) y(\S+) X(\S+) Y(\S+) t0\s*$', row)
            if match:  # line controls (t1, t2...) are left to Hugin's polish
                points.append(match.groups())
    if len(images) < 2 or len(points) * len(images) < _MINIMUM_WORK:
        return None
    first = rows[images[0]]
    size = _value(first, 'w'), _value(first, 'h')
    lens = [_value(first, key) for key in 'vabcde']
    # One rectilinear lens that the other photos link to, one photo size, no translation or shear.
    shared = all(rows[i].count('=0') >= 6 and ' v=0 ' in rows[i] for i in images[1:])
    plain = all((_value(rows[i], 'w'), _value(rows[i], 'h')) == size and _value(rows[i], 'f') == 0
                and not any(_value(rows[i], key) for key in ('TrX', 'TrY', 'TrZ', 'g', 't')) for i in images[:1])
    if not shared or not plain or None in lens:
        return None
    panorama = next(row for row in rows if row.startswith('p '))
    points = np.array(points, float)
    pairs = points[:, :2].astype(int)
    pose = np.radians([[_value(rows[i], key) or 0. for key in 'ypr'] for i in images])
    scale = _value(panorama, 'w') / np.radians(_value(panorama, 'v'))
    return rows, images, size, pose, np.array(lens), pairs, points[:, 2:], scale


def _focal(lens, size):
    return size[0] / 2 / np.tan(np.radians(lens[0]) / 2)


def _rays(xy, lens, size):
    """Image pixels to unit rays in the camera frame (inverts panotools' radial polynomial)."""
    v, a, b, c, d, e = lens
    half = min(size) / 2
    q = (xy - [size[0] / 2 - .5 + d, size[1] / 2 - .5 + e]) / half
    r = np.linalg.norm(q, axis=1)
    u = r.copy()
    for _ in range(6):
        f = (((a * u + b) * u + c) * u + 1 - a - b - c) * u - r
        u -= f / (((4 * a * u + 3 * b) * u + 2 * c) * u + 1 - a - b - c)
    q = q * (u / np.maximum(r, 1e-12))[:, None] * half
    ray = np.c_[q, np.full(len(q), _focal(lens, size))]
    return ray / np.linalg.norm(ray, axis=1)[:, None]


def _rotations(pose):
    """Camera to panorama, x right, y down, z forward."""
    y, p, r = pose.T
    z, o = np.zeros_like(y), np.ones_like(y)

    def matrix(*entries):
        return np.stack(entries, -1).reshape(-1, 3, 3)

    yaw = matrix(np.cos(y), z, np.sin(y), z, o, z, -np.sin(y), z, np.cos(y))
    pitch = matrix(o, z, z, z, np.cos(p), -np.sin(p), z, np.sin(p), np.cos(p))
    roll = matrix(np.cos(r), -np.sin(r), z, np.sin(r), np.cos(r), z, z, z, o)
    return yaw @ pitch @ roll


def _residuals(pose, lens, pairs, rays, size):
    """Chord between the two rays in source pixels, so shrinking the field of view cannot hide error."""
    turns = _rotations(pose)
    return _focal(lens, size) * (np.einsum('nij,nj->ni', turns[pairs[:, 0]], rays[0])
                                 - np.einsum('nij,nj->ni', turns[pairs[:, 1]], rays[1]))


def _initial_pose(count, pairs, xy, lens, size):
    """Chain best-fit pair rotations along the best-supported pairs; None if the photos are not connected."""
    rays = [_rays(xy[:, :2], lens, size), _rays(xy[:, 2:], lens, size)]
    groups = {}
    for index, pair in enumerate(map(tuple, pairs)):
        groups.setdefault(pair, []).append(index)
    turns = {0: np.eye(3)}
    while len(turns) < count:
        edges = [(p, x) for p, x in groups.items() if (p[0] in turns) != (p[1] in turns) and len(x) >= 3]
        if not edges:
            return None
        (i, j), chosen = max(edges, key=lambda item: len(item[1]))
        u, _, vt = np.linalg.svd(rays[0][chosen].T @ rays[1][chosen])
        step = u @ np.diag([1, 1, np.linalg.det(u @ vt)]) @ vt  # ray i = step @ ray j
        if i in turns:
            turns[j] = turns[i] @ step
        else:
            turns[i] = turns[j] @ step.T
    m = np.array([turns[i] for i in range(count)])
    return np.c_[np.arctan2(m[:, 0, 2], m[:, 2, 2]), np.arcsin(-m[:, 1, 2].clip(-1, 1)),
                 np.arctan2(m[:, 1, 0], m[:, 1, 1])]


def _refine(pose, lens, pairs, xy, size, free_lens, check, iterations=60):
    """Levenberg-Marquardt over every photo but the first, plus the chosen lens terms."""
    photos, count, damping = len(pose), len(pairs), 1e-3
    lens_step = np.array([1e-4, 1e-6, 1e-6, 1e-6, 1e-3, 1e-3])

    def rays_of(values):
        return [_rays(xy[:, :2], values, size), _rays(xy[:, 2:], values, size)]

    rays = rays_of(lens)
    error = _residuals(pose, lens, pairs, rays, size)
    unknowns = 3 * photos + len(free_lens)
    free = np.arange(3, unknowns)  # the first photo anchors the rotation
    for _ in range(iterations):
        check()
        blocks = []
        for side in (0, 1):
            block = np.empty((count, 3, 3))
            for axis in range(3):
                moved = pose.copy()
                moved[:, axis] += 1e-6
                change = (_rotations(moved) - _rotations(pose)) / 1e-6
                block[:, :, axis] = _focal(lens, size) * (1 - 2 * side) * np.einsum(
                    'nij,nj->ni', change[pairs[:, side]], rays[side])
            blocks.append(block)
        lens_block = np.empty((count, 3, len(free_lens)))
        for column, term in enumerate(free_lens):
            moved = lens.copy()
            moved[term] += lens_step[term]
            lens_block[:, :, column] = (_residuals(pose, moved, pairs, rays_of(moved), size) - error) / lens_step[term]
        jacobian = np.concatenate([*blocks, lens_block], axis=2)
        columns = np.c_[3 * pairs[:, 0, None] + np.arange(3), 3 * pairs[:, 1, None] + np.arange(3),
                        np.broadcast_to(3 * photos + np.arange(len(free_lens)), (count, len(free_lens)))]
        normal = np.zeros((unknowns, unknowns))
        np.add.at(normal, (columns[:, :, None], columns[:, None, :]),
                  np.einsum('nki,nkj->nij', jacobian, jacobian))
        gradient = np.zeros(unknowns)
        np.add.at(gradient, columns, np.einsum('nki,nk->ni', jacobian, error))
        normal, gradient = normal[np.ix_(free, free)], gradient[free]
        cost = (error ** 2).sum()
        while True:
            step = np.zeros(unknowns)
            step[free] = -np.linalg.solve(normal + damping * np.diag(np.diag(normal) + 1e-12), gradient)
            trial_pose = pose + step[:3 * photos].reshape(photos, 3)
            trial_lens = lens.copy()
            trial_lens[list(free_lens)] += step[3 * photos:]
            trial_rays = rays_of(trial_lens)
            trial = _residuals(trial_pose, trial_lens, pairs, trial_rays, size)
            if (trial ** 2).sum() < cost:
                break
            damping *= 10
            if damping > 1e8:
                return pose, lens, error
        pose, lens, rays, error = trial_pose, trial_lens, trial_rays, trial
        damping = max(damping / 10, 1e-7)
        if cost - (error ** 2).sum() < 1e-7 * cost:
            break
    return pose, lens, error


def solve(project, output, check=lambda: None):
    """Write ``project`` with solved poses and lens to ``output``; False leaves the work to Hugin.

    The variable lines name what autooptimiser -a would have freed, so ``autooptimiser -n`` can polish the
    result once the preset switch is off.
    """
    if disabled():
        return False
    try:
        read = _read(project)
        if read is None:
            return False
        rows, images, size, _, lens, pairs, xy, scale = read
        pose = _initial_pose(len(images), pairs, xy, lens, size)
        if pose is None:
            return False
        pose, lens, _ = _refine(pose, lens, pairs, xy, size, (), check)
        pose, lens, error = _refine(pose, lens, pairs, xy, size, _LENS, check)
    except (OSError, np.linalg.LinAlgError):
        return False
    rms = np.sqrt((error ** 2).sum(1).mean()) / _focal(lens, size) * scale
    if not rms <= _WORST_RMS or not 1 < lens[0] < 170:
        return False
    for number, at in enumerate(images):
        values = dict(zip('ypr', np.degrees(pose[number])))
        if number == 0:
            values.update(zip('vbde', lens[list(_LENS)]))
        for key, value in values.items():
            rows[at] = re.sub(rf' {key}[-\d.eE+]+(?= |$)', f' {key}{value:.10f}', rows[at])
    variables = ['v v0', 'v r0', 'v p0', 'v b0', 'v d0', 'v e0']
    variables += [f'v {key}{number}' for number in range(1, len(images)) for key in 'rpy'] + ['v']
    kept = [row for row in rows if not row.startswith(('v ', 'v\t', '#hugin_optimizerMasterSwitch'))
            and row != 'v']
    at = next(index for index, row in enumerate(kept) if row.startswith('c '))
    kept[at:at] = variables
    kept.append('#hugin_optimizerMasterSwitch 1')
    Path(output).write_bytes(('\n'.join(kept) + '\n').encode('utf-8', 'surrogateescape'))
    return True
