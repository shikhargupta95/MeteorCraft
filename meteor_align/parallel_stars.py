"""Detect faint stars in several processes. SEP holds the GIL, so threads do not help.

Workers die with the parent: a Windows job object (kill on close) plus a watchdog thread
in each worker. worker_pool replaces crashed workers; PoolFailed lets the caller go serial.
"""
import os
import threading

from . import worker_pool
from .worker_pool import PoolFailed

_reader = None


def _parent_gone(parent):
    if os.name == 'nt':
        import ctypes
        kernel = ctypes.windll.kernel32
        kernel.OpenProcess.restype = ctypes.c_void_p
        kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
        handle = kernel.OpenProcess(0x00100000, False, parent)  # SYNCHRONIZE
        if not handle:
            return lambda: True
        return lambda: kernel.WaitForSingleObject(handle, 1000) != 0x102  # not WAIT_TIMEOUT
    import time
    return lambda: time.sleep(1) or os.getppid() != parent


def _watch(parent):
    gone = _parent_gone(parent)
    while not gone():
        pass
    os._exit(1)


def _init(paths, parent):
    global _reader
    from .tiff_luminance import LuminanceReader
    threading.Thread(target=_watch, args=(parent,), daemon=True).start()
    _reader = LuminanceReader(paths, max_bytes=0)


def _detect(index, mask):
    from .panorama_faint_stars import detect_stars
    plane, coverage = _reader.get_full_raw(index, with_coverage=True)
    return detect_stars(plane, mask, coverage=coverage)


def detect_catalogues(paths, masks, indices, processes, check=lambda: None):
    """Return {frame index: StarCatalogue}. `check` raises to cancel; that is never wrapped."""
    return worker_pool.run([(i, _detect, (i, None if masks is None else masks[i])) for i in indices], processes,
                           _init, ([str(p) for p in paths], os.getpid()), check)
