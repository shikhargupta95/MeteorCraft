"""Develop camera raw files into the TIFF photos the rest of the app reads."""

RAW_SUFFIXES = frozenset((".nef", ".cr2", ".cr3", ".arw", ".dng"))


def is_raw(path):
    """By file name only."""
    raise NotImplementedError


def raw_info(path):
    """Header only: dict(width, height, bit_depth=16) of the upright developed photo.

    Raises ValueError with a translated reason when the file cannot be developed.
    """
    raise NotImplementedError


def estimated_bytes(info):
    """Upper bound of the developed TIFF's size on disk."""
    raise NotImplementedError


def developed_path(raw, folder):
    """Where `raw` is developed to: stable, and distinct for equal names from different folders."""
    raise NotImplementedError


def is_current(raw, folder):
    """True when developed_path exists and was made from this exact raw file by the current recipe."""
    raise NotImplementedError


def develop(raws, folder, progress=None, cancelled=None):
    """Develop outside this process, reusing current results. progress(done, total, message).

    Returns [dict(raw=str, path=str) or dict(raw=str, error=str)] in input order; unfinished rows are left out
    after cancellation. Each TIFF appears complete or not at all.
    """
    raise NotImplementedError


def is_developed(path):
    """True for a TIFF written by develop(): its lens distortion is uncorrected."""
    raise NotImplementedError
