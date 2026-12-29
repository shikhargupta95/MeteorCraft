"""Copy and encode large project documents without repeating work on their alignment evidence."""

import copy
import json

# Star matches and base geometry are ~98% of an aligned project. An alignment writes them once and later code
# replaces them whole, never in place, so copies of a project can share them.
SHARED_EVIDENCE = frozenset(("original_pairs", "holdout", "chart", "base_identity"))


def snapshot_copy(value):
    """Copy a JSON-shaped project document ~2x faster than copy.deepcopy (no memo; other types fall back)."""
    kind = type(value)
    if kind is dict:
        return {key: _copy_alignment(item) if key == "stitch_alignment" and type(item) is dict else snapshot_copy(item)
                for key, item in value.items()}
    if kind is list:
        return [snapshot_copy(item) for item in value]
    if kind in (str, int, float, bool, type(None)):
        return value
    if kind is tuple:
        return tuple(snapshot_copy(item) for item in value)
    return copy.deepcopy(value)


def _copy_alignment(model):
    return {key: item if key in SHARED_EVIDENCE else snapshot_copy(item) for key, item in model.items()}


def json_text(value, depth=3, *, canonical=False):
    """Compact JSON, encoded one photo at a time: the C encoder holds the GIL and would freeze the window.

    `canonical` is for checksums: ASCII only, with sorted keys.
    """
    if depth and type(value) is dict and all(type(key) is str for key in value):
        rows = sorted(value.items()) if canonical else value.items()
        return "{" + ",".join(f"{json.dumps(key, ensure_ascii=canonical)}:{json_text(item, depth - 1, canonical=canonical)}"
                              for key, item in rows) + "}"
    if depth and type(value) is list:
        return "[" + ",".join(json_text(item, depth - 1, canonical=canonical) for item in value) + "]"
    return json.dumps(value, ensure_ascii=canonical, sort_keys=canonical, allow_nan=False, separators=(",", ":"))
