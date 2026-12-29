"""Align meteor frames to an external base in several processes: plate solve, base check, candidates.

worker_pool replaces crashed workers and keeps finished frames; PoolFailed means processes cannot run
here, so the caller can go serial. The base chart must already be verified, so every worker aligns
against the same chart.
"""
import logging
import os
import threading
import time
from contextlib import contextmanager

from . import worker_pool
from .parallel_stars import _watch
from .worker_pool import PoolFailed

JOB_BYTES = 1300 * 1024**2  # measured peak working set ~1.21 GB per frame (24 MP, CPU sky)
_THREAD_LIMITS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


def _init(parent):
    import cv2
    from . import sky_segment
    threading.Thread(target=_watch, args=(parent,), daemon=True).start()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    sky_segment._gpu_failed = True  # one process owns the GPU; workers segment sky on the CPU


def _align(path, record):
    from . import external_panorama, stitch_meteor
    never = lambda: False
    try:
        model, metrics, _ = external_panorama.solve(path, record, never, lambda _: None)
        candidates = stitch_meteor.locate_candidates(path, model, record["image"], never)
    except (ValueError, OSError) as error:
        return None, str(error)
    return (model, metrics, candidates), None


@contextmanager
def _single_threaded_children():
    """Spawned workers inherit the environment: one BLAS thread each (saves ~1.5 GB commit per worker)."""
    saved = {name: os.environ.get(name) for name in _THREAD_LIMITS}
    os.environ.update({name: "1" for name in _THREAD_LIMITS})
    try:
        yield
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def align(jobs, processes, check=lambda: None, done=lambda count: None):
    """jobs: [(key, path, record)]. Returns {key: ((model, metrics, candidates), None) or (None, reason)}.

    `check` raises to cancel; that is never wrapped. `done(count)` reports progress in the parent.
    """
    log, started = logging.getLogger(__name__), time.perf_counter()
    try:
        with _single_threaded_children():
            result = worker_pool.run([(key, _align, (path, record)) for key, path, record in jobs], processes,
                                     _init, (os.getpid(),), check, done, suspect=lambda value: value[0] is None)
    except PoolFailed as error:
        log.info("meteor alignment pool failed after %.1fs, %d processes, %d jobs; going serial: %s",
                 time.perf_counter() - started, processes, len(jobs), error)
        raise
    log.info("meteor alignment pool: %d processes, %d jobs, %.1fs", processes, len(jobs), time.perf_counter() - started)
    return result
