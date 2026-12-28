"""Place a meteor window on an external panorama by registering bright stars.

A rough chart (frame pixel -> panorama pixel, good to about 350 px) is refined near one streak:
a shift/rotation/scale search on the brightest stars, then a local quadratic fit.  A quarter of the
stars is never fitted; the match rate of those held-out stars, against the rate a displaced copy
gets by chance, is the acceptance gate.  Pure numpy/scipy/cv2; nothing here touches project state.
"""
import cv2
import numpy as np
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree

TEMPLATE = 45        # brightest frame stars used by the search
DENSITY = 1.6        # panorama stars offered to the search per template star
MARGIN = 350         # largest shift the search can bridge, pixels
HOLDOUT_TOL = 4      # held-out star counts as matched within this many pixels
MIN_HELD_OUT = .25   # and the match rate must beat this and 4x the chance rate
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


def _basis(xy, centre):
    x, y = ((xy - centre) / 500).T
    return np.column_stack([np.ones(len(x)), x, y, x * x, x * y, y * y])


def _similarity(template, pano, centre, tol=6, scale=.12, rotation=.14):
    """Most-voted similarity (complex a, b about centre) from bright-pair hypotheses: (inliers, (a, b))."""
    t = (template - centre) @ [1, 1j]
    q = (pano - centre) @ [1, 1j]
    tree = cKDTree(pano - centre)
    near = [np.flatnonzero(abs(q - z) < MARGIN + 80) for z in t]
    scales, shifts = [], []
    for i in range(min(25, len(t))):
        for j in range(i + 1, min(25, len(t))):
            v = t[j] - t[i]
            if abs(v) < 200:
                continue
            a = (q[near[j]][:, None] - q[near[i]][None]) / v
            jj, ii = np.nonzero((abs(abs(a) - 1) < scale) & (abs(np.angle(a)) < rotation))
            if not len(ii):
                continue
            a = a[jj, ii]
            b = q[near[i]][ii] - a * t[i]
            keep = abs(b) < MARGIN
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
    """Outcome of one registration. `accept` is the gate; `map` is valid only near `centre`."""

    def __init__(self, accept, why, inliers=0, held_out=0., chance=0., coef=None, centre=None):
        self.accept, self.why, self.inliers, self.held_out, self.chance = accept, why, inliers, held_out, chance
        self.coef, self.centre = coef, centre

    def map(self, xy):
        return _basis(np.asarray(xy, float), self.centre) @ self.coef


def register(frame, centre, pano, strength, radius=500):
    """Register `frame` (rough-chart pixels, brightest first, streak stars removed) near `centre`.

    `pano` / `strength` are panorama star positions and strengths covering at least radius + MARGIN
    around `centre`.  Rejects, rather than guessing, when the panorama is too sparse there."""
    centre = np.asarray(centre, float)
    tree = cKDTree(pano)

    def brightest(r, n):
        i = np.array(tree.query_ball_point(centre, r + MARGIN))
        return None if len(i) < 60 else pano[i[np.argsort(-strength[i])][:int(n)]]

    inside = frame[np.hypot(*(frame - centre).T) < radius][:TEMPLATE]
    if len(inside) < 30:
        return Placement(False, "few frame stars")
    window = brightest(radius, TEMPLATE * ((radius + MARGIN) / radius) ** 2 * DENSITY)
    if window is None:
        return Placement(False, "sparse panorama")
    votes, found = _similarity(inside, window, centre)
    if found is None or votes < 9:
        return Placement(False, "no similarity found", votes)
    a, b = found

    def move(xy):
        z = a * ((xy - centre) @ [1, 1j]) + b
        return np.c_[z.real, z.imag] + centre

    coef = None
    for r, n, tol in _ROUNDS:
        take = np.flatnonzero(np.hypot(*(frame - centre).T) < r)[:n]
        mine, held = frame[take], take % 4 == 0   # held-out set depends on the star's rank only
        pool = brightest(r, n * ((r + MARGIN) / r) ** 2 * 1.7)
        if pool is None:
            break
        near = cKDTree(pool)
        d, j = near.query(move(mine))
        use = (d < tol) & ~held
        if use.sum() < 9:
            break
        coef = np.linalg.lstsq(_basis(mine[use], centre), pool[j[use]], rcond=None)[0]
        move = lambda xy, c=coef: _basis(xy, centre) @ c
    if coef is None:
        return Placement(False, "refinement failed", votes)
    rate = (near.query(move(mine[held]))[0] < HOLDOUT_TOL).mean()
    chance = np.mean([(near.query(move(mine[held]) + 30 * np.array([np.cos(t), np.sin(t)]))[0] < HOLDOUT_TOL).mean()
                      for t in np.arange(0, 6.28, .7)])
    return Placement(bool(rate > MIN_HELD_OUT and rate > 4 * chance), "gate", votes, float(rate), float(chance), coef, centre)


def place(frame, centre, pano, strength):
    """`register` at the usual radius, widening once when the first attempt does not pass."""
    best = None
    for radius in _RADII:
        found = register(frame, centre, pano, strength, radius)
        if found.accept or found.why == "sparse panorama":
            return found
        best = found if best is None or found.held_out >= best.held_out else best
    return best
