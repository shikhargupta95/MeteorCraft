"""The same meteor caught by two cameras. Only reports it: ticks and rendering are not touched."""
from functools import lru_cache

import cv2
import numpy as np
import tifffile

from .batch_solver import frame_metadata
from .camera_lens import camera_key

PARALLEL = .995         # |dot| of the two trail axes
OFFSET = 1 / 300        # of the base width; real pairs measure 1-8 px on 6048, the nearest false one 110
MAX_SECONDS = 600       # the two camera clocks differ by about two minutes


@lru_cache(maxsize=4096)
def _camera(path):
    return camera_key(path)


@lru_cache(maxsize=4096)
def _time(path):
    try:
        return frame_metadata(path).get("time_seconds")
    except (OSError, ValueError, SyntaxError, tifffile.TiffFileError):
        return None


def _one_camera(first, second):
    """camera_key also separates a developed raw from the same body's TIFF export; they are still one camera."""
    if len(first) != len(second):
        first, second = first[:5], second[:5]
    return first == second


def _line(target):
    """Centre, unit axis and half length of an outline's smallest rectangle."""
    box = cv2.boxPoints(cv2.minAreaRect(np.asarray(target, dtype=np.float32))).astype(float)
    axis = max(box[1] - box[0], box[2] - box[1], key=np.linalg.norm)
    length = np.linalg.norm(axis)
    return (box.mean(axis=0), axis / length, length / 2) if length else None


def same_meteors(items, base_width, camera_of=_camera, time_of=_time):
    """{key: [keys of the same meteor]} from (key, frame path, candidate) triples on one base."""
    rows = []
    for key, path, item in items:
        if item.get("target") and not (item.get("star_trail") or item.get("not_meteor")):
            line = _line(item["target"])
            if line:
                rows.append((key, path, *line))
    if len(rows) < 2 or not base_width:
        return {}
    centre, axis, half = (np.array([row[index] for row in rows]) for index in (2, 3, 4))
    result = {}
    for i, (key, path, c, u, h) in enumerate(rows[:-1]):
        delta, v, reach = centre[i+1:] - c, axis[i+1:], half[i+1:]
        dot = v @ u
        along = delta @ u
        low = np.maximum(-h, along - reach * np.abs(dot))
        high = np.minimum(h, along + reach * np.abs(dot))
        with np.errstate(divide="ignore", invalid="ignore"):
            # across, between the two lines at the middle of the stretch both cover
            step = ((low + high) / 2 - along) / dot
            point = delta + v * step[:, None]
            across = np.abs(point[:, 1] * u[0] - point[:, 0] * u[1])
        for j in np.nonzero((np.abs(dot) > PARALLEL) & (low < high) & (across <= base_width * OFFSET))[0]:
            other, other_path = rows[i+1+j][:2]
            cameras = camera_of(path), camera_of(other_path)
            if None in cameras or _one_camera(*cameras):
                continue
            times = time_of(path), time_of(other_path)
            if None not in times and abs(times[0] - times[1]) > MAX_SECONDS:
                continue
            result.setdefault(key, []).append(other)
            result.setdefault(other, []).append(key)
    return result
