"""Place a meteor window on an external panorama by registering bright stars.

A rough chart (frame pixel -> panorama pixel, good to about 350 px) is refined near one streak:
a shift/rotation/scale search on the brightest stars, then a local quadratic fit.  A quarter of the
stars is never fitted; the match rate of those held-out stars, against the rate a displaced copy
gets by chance, is the acceptance gate.  Pure numpy/scipy/cv2; nothing here touches project state.

Lengths below are chart pixels on an 18344-pixel-wide panorama (where this was tuned) and scale
linearly with the chart width: pass scale = width / 18344.
shortcut: constants tuned on one ICE panorama, revisit with more data.
"""
import cv2
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

REFERENCE_WIDTH = 18344
TEMPLATE = 45        # brightest frame stars used by the search
DENSITY = 1.6        # panorama stars offered to the search per template star
MARGIN = 350         # largest shift the search can bridge
HOLDOUT_TOL = 4      # a held-out star counts as matched within this distance
MIN_HELD_OUT = .25   # and the match rate must beat this and 4x the chance rate
CHANCE_PROBE = 30    # distance of the displaced copies that measure the chance rate
FULL, ZERO = 600, 900  # a placement is trusted within FULL of its centre and fades out by ZERO
_RADII = (500, 900)
_ROUNDS = ((500, 60, 9), (500, 80, 8), (500, 120, 7), (600, 200, 6), (600, 300, 5), (600, 300, 4), (600, 300, 4))


def find_stars(gray, limit, fine=1.5, coarse=6., valid=None):
    """Brightest difference-of-Gaussians maxima of one plane: (xy, strength), brightest first."""
    a = gray.astype(np.float32)
    d = cv2.GaussianBlur(a, (0, 0), fine) - cv2.GaussianBlur(a, (0, 0), coarse)
    if valid is not None:
        d[~valid] = 0
    y, x = np.nonzero((d == maximum_filter(d, 9)) & (d > 0))
    order = np.argsort(-d[y, x])[:limit]
    return np.c_[x[order], y[order]].astype(float) + .5, d[y, x][order]


def _basis(xy, centre, scale):
    x, y = ((xy - centre) / (500 * scale)).T
    return np.column_stack([np.ones(len(x)), x, y, x * x, x * y, y * y])


def _similarity(template, pano, centre, scale, tol=6, grow=.12, rotation=.14):
    """Most-voted similarity (complex a, b about centre) from bright-pair hypotheses: (inliers, (a, b))."""
    reach, tol = MARGIN * scale, tol * scale
    t = (template - centre) @ [1, 1j]
    q = (pano - centre) @ [1, 1j]
    tree = cKDTree(pano - centre)
    near = [np.flatnonzero(abs(q - z) < reach + 80 * scale) for z in t]
    scales, shifts = [], []
    for i in range(min(25, len(t))):
        for j in range(i + 1, min(25, len(t))):
            v = t[j] - t[i]
            if abs(v) < 200 * scale:
                continue
            a = (q[near[j]][:, None] - q[near[i]][None]) / v
            jj, ii = np.nonzero((abs(abs(a) - 1) < grow) & (abs(np.angle(a)) < rotation))
            if not len(ii):
                continue
            a = a[jj, ii]
            b = q[near[i]][ii] - a * t[i]
            keep = abs(b) < reach
            scales.append(a[keep])
            shifts.append(b[keep])
    if not scales:
        return 0, None
    a, b = np.concatenate(scales), np.concatenate(shifts)
    best = (0, None)
    for s in range(0, len(a), 20000):
        p = a[s:s + 20000, None] * t[None] + b[s:s + 20000, None]
        d, _ = tree.query(np.stack([p.real, p.imag], -1), distance_upper_bound=tol, workers=-1)
        n = np.isfinite(d).sum(1)
        k = n.argmax()
        if n[k] > best[0]:
            best = (int(n[k]), (a[s + k], b[s + k]))
    return best


class Placement:
    """Outcome of one registration. `accept` is the gate; `map` is valid only near `centre`.

    held_pairs: (rows of `frame`, matched panorama star, where the fit puts it) for the held-out stars."""

    def __init__(self, accept, why, inliers=0, held_out=0., chance=0., coef=None, centre=None, scale=1., held_pairs=None):
        self.accept, self.why, self.inliers, self.held_out, self.chance = accept, why, inliers, held_out, chance
        self.coef, self.centre, self.scale, self.held_pairs = coef, centre, scale, held_pairs

    def map(self, xy):
        return _basis(np.asarray(xy, float), self.centre, self.scale) @ self.coef

    def window(self):
        """The storable form: a displacement polynomial about the centre, applied by `shift`."""
        s = 500 * self.scale
        identity = np.array([[*self.centre], [s, 0], [0, s], [0, 0], [0, 0], [0, 0]])
        return dict(centre=[float(v) for v in self.centre], scale=float(s), delta=(self.coef - identity).tolist())


def shift(windows, xy):
    """Displacement the registered windows add to chart pixels `xy`: full near a centre, fading to zero."""
    xy = np.asarray(xy, float)
    total, weight = np.zeros_like(xy), np.zeros(len(xy))
    ok = np.isfinite(xy).all(axis=1)
    for w in windows:
        centre, s = np.asarray(w["centre"]), w["scale"] / 500
        away = xy[ok] - centre
        r = np.hypot(*away.T)
        inside = away * np.minimum(1, FULL * s / np.maximum(r, 1e-9))[:, None]   # the quadratic is not trusted farther out
        k = np.clip((ZERO - r / s) / (ZERO - FULL), 0, 1)
        k = k * k * (3 - 2 * k)
        total[ok] += k[:, None] * (_basis(inside + centre, centre, s) @ np.asarray(w["delta"]))
        weight[ok] += k
    return total / np.maximum(weight, 1)[:, None]


def register(frame, centre, pano, strength, scale=1., radius=500):
    """Register `frame` (rough-chart pixels, brightest first, streak stars removed) near `centre`.

    `pano` / `strength` are panorama star positions covering at least radius + MARGIN around `centre`.
    Rejects, rather than guessing, when the panorama is too sparse there."""
    centre, radius = np.asarray(centre, float), radius * scale
    tree = cKDTree(pano)

    def brightest(r, n):
        i = np.array(tree.query_ball_point(centre, r + MARGIN * scale))
        return None if len(i) < 60 else pano[i[np.argsort(-strength[i])][:int(n)]]

    row = np.flatnonzero(np.hypot(*(frame - centre).T) < radius)[:TEMPLATE]
    if len(row) < 30:
        return Placement(False, "few frame stars")
    window = brightest(radius, TEMPLATE * ((radius + MARGIN * scale) / radius) ** 2 * DENSITY)
    if window is None:
        return Placement(False, "sparse panorama")
    votes, found = _similarity(frame[row], window, centre, scale)
    if found is None or votes < 9:
        return Placement(False, "no similarity found", votes)
    a, b = found

    def move(xy):
        z = a * ((xy - centre) @ [1, 1j]) + b
        return np.c_[z.real, z.imag] + centre

    coef = None
    for r, n, tol in _ROUNDS:
        r, tol = r * scale, tol * scale
        take = np.flatnonzero(np.hypot(*(frame - centre).T) < r)[:n]
        mine, held = frame[take], take % 4 == 0   # the held-out set depends on a star's rank only
        pool = brightest(r, n * ((r + MARGIN * scale) / r) ** 2 * 1.7)
        if pool is None:
            break
        near = cKDTree(pool)
        d, j = near.query(move(mine))
        use = (d < tol) & ~held
        if use.sum() < 9:
            break
        coef = np.linalg.lstsq(_basis(mine[use], centre, scale), pool[j[use]], rcond=None)[0]
        move = lambda xy, c=coef: _basis(xy, centre, scale) @ c
    if coef is None:
        return Placement(False, "refinement failed", votes)
    where = move(mine[held])
    d, j = near.query(where)
    hit = d < HOLDOUT_TOL * scale
    rate = hit.mean()
    chance = np.mean([(near.query(where + CHANCE_PROBE * scale * np.array([np.cos(t), np.sin(t)]))[0] < HOLDOUT_TOL * scale).mean()
                      for t in np.arange(0, 6.28, .7)])
    pairs = (take[held][hit], pool[j[hit]], where[hit])
    return Placement(bool(rate > MIN_HELD_OUT and rate > 4 * chance), "gate", votes, float(rate), float(chance),
                     coef, centre, scale, pairs)


def place(frame, centre, pano, strength, scale=1.):
    """`register` at the usual radius, widening once when the first attempt does not pass."""
    best = None
    for radius in _RADII:
        found = register(frame, centre, pano, strength, scale, radius)
        if found.accept or found.why == "sparse panorama":
            return found
        best = found if best is None or found.held_out >= best.held_out else best
    return best
