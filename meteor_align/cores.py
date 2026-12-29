"""Which processor cores the app and its worker processes use on PCs that mix fast and efficiency cores.

A native fault in any thread ends its process, so the app itself stays on the efficiency cores and
only replaceable worker processes run on the fast ones. Affinity applies to one process and is
inherited by the processes it starts; other programs are never affected.
"""
import os
from functools import lru_cache

MODES = ("split", "efficiency", "all")  # app on efficiency cores and workers on fast ones; everything on efficiency; no choice
MIN_EFFICIENCY = 8  # fewer than this cannot carry the app; such PCs run as "all"
RETRIES = 2  # new worker pools on the fast cores before the work moves to the efficiency cores

fallbacks = 0  # times this session the fast cores were given up on; the UI offers "efficiency" when it grows


def _kernel():
    import ctypes
    from ctypes import wintypes
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
    kernel.GetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
    kernel.GetLogicalProcessorInformationEx.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(wintypes.DWORD)]
    return kernel


def _core_classes():
    """[(efficiency class, group, mask)] per physical core; a higher class is a faster core."""
    import ctypes
    import struct
    from ctypes import wintypes
    kernel, size = _kernel(), wintypes.DWORD(0)
    kernel.GetLogicalProcessorInformationEx(0, None, ctypes.byref(size))  # RelationProcessorCore
    buffer = ctypes.create_string_buffer(size.value)
    if not kernel.GetLogicalProcessorInformationEx(0, buffer, ctypes.byref(size)):
        raise ctypes.WinError(ctypes.get_last_error())
    raw, at, found = buffer.raw[:size.value], 0, []
    while at < len(raw):
        length = struct.unpack_from("<I", raw, at + 4)[0]
        mask, group = struct.unpack_from("<QH", raw, at + 32)
        found.append((raw[at + 9], group, mask))
        at += length
    return found


@lru_cache(maxsize=1)
def layout():
    """(fast mask, efficiency mask), or None when this PC has one core type or too few efficiency cores."""
    if os.name != "nt":
        return None
    try:
        found = _core_classes()
    except (OSError, AttributeError, ValueError):
        return None
    top = max((kind for kind, _, _ in found), default=0)
    if any(group for _, group, _ in found):  # more than 64 processors: affinity is per group
        return None
    fast = sum(mask for kind, _, mask in found if kind == top)
    slow = sum(mask for kind, _, mask in found if kind < top)
    return (fast, slow) if bin(slow).count("1") >= MIN_EFFICIENCY else None


def mode():
    from .storage import config
    return config()["core_use"] if layout() else "all"


def affinity():
    import ctypes
    kernel, mine, machine = _kernel(), ctypes.c_size_t(), ctypes.c_size_t()
    if not kernel.GetProcessAffinityMask(kernel.GetCurrentProcess(), ctypes.byref(mine), ctypes.byref(machine)):
        raise ctypes.WinError(ctypes.get_last_error())
    return mine.value


def pin(mask):
    """Keep this process on these cores. Best effort: a refusal leaves it where it was."""
    if not mask:
        return False
    try:
        kernel = _kernel()
        return bool(kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), mask))
    except (OSError, AttributeError):
        return False


def pin_app():
    """Apply the saved choice to the app itself, at start and after the setting changes."""
    if layout():
        fast, slow = layout()
        pin(fast | slow if mode() == "all" else slow)


def attempts():
    """[(mask, share of workers)] to try in order when worker processes crash; None keeps the inherited cores.

    The last one runs a single worker: a crash for lack of memory passes there, and work that still
    crashes is reported instead of being moved into the app.
    """
    chosen = mode()
    if chosen == "all":
        return [(None, 1.)] * (1 + RETRIES) + [(None, 0.)]
    fast, slow = layout()
    if chosen == "efficiency":
        return [(slow, 1.)] * (1 + RETRIES) + [(slow, 0.)]
    return [(fast, 1.)] * (1 + RETRIES) + [(slow, 1.), (slow, 0.)]


def is_fast(mask):
    return bool(mask and layout() and mask == layout()[0])


def gave_up():
    global fallbacks
    fallbacks += 1
