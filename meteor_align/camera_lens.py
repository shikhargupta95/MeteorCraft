"""One lens model for a tripod camera, fitted on catalog stars from several of its frames.

A single photo's solve leaves the lens poorly determined outside the centre: on 67 frames of one camera
k2 ran into both fit bounds. Frames that share a lens pin it down to a fraction of a pixel at the corners.
A lens is (focal px, principal point x, y as fractions of the size, k1, k2), rectilinear only.
"""
import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial import cKDTree

from .raw_input import SOFTWARE_PREFIX
from .stitch_meteor import chart_pixels
from .stitch_stars import camera_rays, check, monotone, rotation


def _camera_tags(path):
    """[make, model, body serial, lens, focal mm, width, height], unknown ones empty; None if unreadable.

    A developed raw has "raw" before the size: its distortion is uncorrected, while another TIFF of the same
    camera may be lens corrected, so the two never share a lens.
    """
    try:
        with Image.open(path) as image:
            size, tags = image.size, image.getexif()
            exif = tags.get_ifd(0x8769)
            names = [tags.get(271), tags.get(272), exif.get(42033), exif.get(42036)]
            raw = ["raw"] if str(tags.get(305) or "").startswith(SOFTWARE_PREFIX) else []
        focal = float(exif.get(37386) or 0)
    except (OSError, KeyError, TypeError, ValueError, ZeroDivisionError, SyntaxError, Image.DecompressionBombError):
        return None
    names = [str(value or "").strip("\0 ") for value in names]
    return [*names, focal if 0 < focal < float("inf") else "", *raw, *size]


def camera_key(path):
    """Camera body, lens, focal length and pixel size from EXIF; None when it cannot identify a camera."""
    tags = _camera_tags(path)
    return tags if tags and tags[1] and tags[4] else None


def camera_match(path, camera):
    """True when EXIF names this camera_key, False when it names another, None when it cannot say."""
    tags = _camera_tags(path)
    if tags == camera:
        return True
    # A field both sides carry and disagree on; an edited export that dropped fields decides nothing.
    # So do a developed raw and any other photo that names a camera.
    if tags and (any(a and b and a != b for a, b in zip(tags[:5], camera[:5]))
                 or tags[1] and len(tags) != len(camera)):
        return False
    return None


def _unit(model):
    return max(.7, max(model["size"]) / 1600)  # the chart scale the alignment gate uses


def _with_lens(model, lens, orientation):
    focal, cx, cy, k1, k2 = map(float, lens)
    return {**model, "focal": focal, "params": [0., 0., 0., 0., cx, cy, k1, k2],
            "orientation": np.asarray(orientation).tolist()}


def _camera_rays(model, points):
    return camera_rays(points, np.asarray(model["size"], float), model["kind"], model["focal"],
                       np.asarray(model["params"]))


def _pose(model, lens, points, sky):
    base = _with_lens(model, lens, np.eye(3))
    return _with_lens(model, lens, rotation(_camera_rays(base, points), sky))


def _match(model, points, sky, radius):
    """Mutual nearest neighbours between the image's stars and catalog stars, radius in image pixels."""
    world = _camera_rays(model, points) @ np.asarray(model["orientation"])
    distance, index = cKDTree(sky).query(world)
    reverse = cKDTree(world).query(sky)[1]
    found = np.flatnonzero((distance * model["focal"] < radius) & (reverse[index] == np.arange(len(points))))
    return found, index[found]


def _errors(model, points, sky):
    """Catalog minus detected position in image pixels (N x 2)."""
    chart = dict(kind=0, size=model["size"], pose=model["orientation"], distortion=model["params"][6:8],
                 scale=model["focal"],
                 center=(np.asarray(model["size"]) - 1) / 2 + np.multiply(model["params"][4:6], model["size"]))
    return np.nan_to_num(chart_pixels(sky, chart) - points, nan=1e3)


def _posed(solved, points, lens, sky):
    """Orientation of one solved image under a fixed lens, with its catalog pairs; None if too few."""
    unit = _unit(solved)
    size = np.asarray(solved["size"], float)
    found, star = _match(solved, points, sky, 3 * unit)
    # The image's own solve is only trustworthy near the centre: start the pose there, then widen.
    central = np.linalg.norm(points[found] - (size - 1) / 2, axis=1) < .25 * np.linalg.norm(size)
    if central.sum() < 5:
        return None
    model = _pose(solved, lens, points[found[central]], sky[star[central]])
    for tolerance in (10, 5, 2.7, 1.6, 1, 1):
        found, star = _match(model, points, sky, 1.5 * tolerance * unit)
        keep = np.linalg.norm(_errors(model, points[found], sky[star]), axis=1) < tolerance * unit
        if keep.sum() < 12:
            return None
        found, star = found[keep], star[keep]
        model = _pose(solved, lens, points[found], sky[star])
    return model, points[found], sky[star]


def repose(solved, points, lens, sky):
    """The solved image re-oriented under the shared lens, or None when the lens does not fit its stars.

    A wrong lens still fits the centre, so it must explain nearly as many catalog stars as the own solve
    (frames of the fitted camera reach 92% or far more; the own solve also collects some noise peaks).
    """
    posed = _posed(solved, points, lens, sky)
    if posed is None or len(posed[1]) < .8 * len(_match(solved, points, sky, _unit(solved))[0]):
        return None
    return posed[0]


def _offsets(model, points, sky):
    """Image pixels between each identified star and its catalog position, by detected star index."""
    found, star = _match(model, points, sky, _unit(model))
    world = _camera_rays(model, points[found]) @ np.asarray(model["orientation"])
    return dict(zip(found.tolist(), np.linalg.norm(world - sky[star], axis=1) * model["focal"]))


def repose_by_stars(solved, points, lens, sky, held):
    """repose for an image EXIF cannot tie to the camera: its stars alone must show the lens is its own.

    Returns the model (or None) and the reason. held are catalog stars the pose is not fitted to.
    """
    shared = repose(solved, points, lens, sky)
    if shared is None:
        return None, "explains too few of its catalog stars"
    own, found = (_offsets(model, points, held) for model in (solved, shared))
    both = sorted(own.keys() & found.keys())
    before, after = (float(np.median([row[i] for i in both])) if both else 0. for row in (own, found))
    # An own solve that is poor at the corners is easy to beat with a wrong lens, so the lens must also
    # reach them: share of detected stars it identifies far from the centre against near it. The right lens
    # gave 0.53 to 0.73 on three real bases; k2 wrong by 0.01 gave 0.33, by 0.03 gave 0.01.
    size = np.asarray(shared["size"], float)
    radius = np.linalg.norm(points - (size - 1) / 2, axis=1) / (np.linalg.norm(size) / 2)
    hit = np.zeros(len(points), bool)
    hit[_match(shared, points, np.r_[sky, held], _unit(shared))[0]] = True
    near, far = radius < .4, radius >= .6
    reach = hit[far].mean() / max(hit[near].mean(), 1e-9) if near.any() and far.sum() >= 20 else 0
    reason = (f"held-out stars {len(found)} against {len(own)} with its own lens, median {after:.2f} against "
              f"{before:.2f} px on those both identify, corner reach {reach:.2f}")
    # The own solve was fitted to the central stars, so allow it a small edge there.
    good = len(found) >= .9 * len(own) and after <= before + .25 * _unit(shared) and reach >= .4
    return (shared if good else None), reason


def fit_lens(solves, sky, cancelled=lambda: False):
    """Shared lens of [(solved model, star pixels)] from one rectilinear camera, or None.

    Each image keeps its own rotation, solved in closed form for every trial lens.
    """
    params = np.array([row[0]["params"] for row in solves])
    focal = np.median([row[0]["focal"] * np.exp(row[0]["params"][3]) for row in solves])
    lens = np.r_[focal, np.median(params[:, 4:8], axis=0)]
    unit = _unit(solves[0][0])
    poses = []
    for solved, points in solves:
        check(cancelled)
        posed = _posed(solved, points, lens, sky)
        if posed is not None:
            poses.append((posed[0], points))
    if len(poses) < 5:
        return None
    bounds = ([.85 * focal, -.15, -.15, -.7, -.4], [1.15 * focal, .15, .15, .7, .4])
    for tolerance in (8, 4, 2.4, 1.6, 1, .9, .9):
        check(cancelled)
        pairs = []
        for model, points in poses:
            found, star = _match(model, points, sky, 1.5 * tolerance * unit)
            keep = np.linalg.norm(_errors(model, points[found], sky[star]), axis=1) < tolerance * unit
            if keep.sum() >= 12:
                pairs.append((model, points, points[found][keep], sky[star][keep]))
        if len(pairs) < 5:
            return None

        def residual(value):
            return np.concatenate([_errors(_pose(model, value, p, s), p, s).ravel() for model, _, p, s in pairs])

        lens = least_squares(residual, np.clip(lens, *bounds), bounds=bounds, loss="soft_l1",
                             f_scale=.4 * unit, x_scale=[20, .003, .003, .03, .03]).x
        poses = [(_pose(model, lens, p, s), points) for model, points, p, s in pairs]
    error = np.linalg.norm(residual(lens).reshape(-1, 2), axis=1)
    size = np.asarray(solves[0][0]["size"], float)
    corners = np.array([[0, 0], [size[0], 0], [0, size[1]], size])
    model = _with_lens(solves[0][0], lens, np.eye(3))
    if np.median(error) > .6 * unit or not monotone(corners, size, model["kind"], model["focal"],
                                                    np.asarray(model["params"])):
        return None
    return lens.tolist()
