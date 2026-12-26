"""Detect faint stars in several processes. SEP holds the GIL, so threads do not help.

Workers die with the parent: a Windows job object (kill on close) plus a watchdog thread
in each worker. Any pool-level failure is reported as PoolFailed so the caller can go serial.
"""
import multiprocessing
import os
import threading
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import nullcontext
from types import SimpleNamespace

_reader = None


class PoolFailed(RuntimeError):
    """The pool could not run (spawn, crash or worker error); nothing partial is returned."""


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
    return index, detect_stars(plane, mask, coverage=coverage)


def detect_catalogues(paths, masks, indices, processes, check=lambda: None):
    """Return {frame index: StarCatalogue}. `check` raises to cancel; that is never wrapped."""
    from .desktop_stitch import _WindowsJob
    result, procs, ok, cancelled = {}, [], False, []
    try:
        with (_WindowsJob() if os.name == 'nt' else nullcontext()) as job:
            pool = ProcessPoolExecutor(
                processes, mp_context=multiprocessing.get_context('spawn'),
                initializer=_init, initargs=([str(p) for p in paths], os.getpid()))
            try:
                pending = {pool.submit(_detect, i, None if masks is None else masks[i]) for i in indices}
                # shortcut: _processes is private; spawn starts every worker on the first submit.
                procs = list(pool._processes.values())
                if job:
                    for p in procs:
                        job.assign(SimpleNamespace(pid=p.pid, poll=lambda p=p: None if p.is_alive() else 0))
                while pending:
                    try:
                        check()
                    except BaseException:
                        cancelled.append(True)  # a cancel may be any exception type (even an OSError)
                        raise
                    done, pending = wait(pending, timeout=.25, return_when=FIRST_COMPLETED)
                    for future in done:
                        index, catalogue = future.result()
                        result[index] = catalogue
                ok = True
            finally:
                if not ok:
                    for p in procs:
                        p.kill()
                pool.shutdown(wait=True, cancel_futures=True)
    except PoolFailed:
        raise
    except Exception as error:
        import cv2
        if not cancelled and (isinstance(error, (OSError, RuntimeError, ValueError, ImportError, MemoryError, cv2.error))
                              or type(error).__name__ == 'BrokenProcessPool'):
            raise PoolFailed(f'{error} (worker exit codes {[p.exitcode for p in procs]})') from error
        raise
    return result
