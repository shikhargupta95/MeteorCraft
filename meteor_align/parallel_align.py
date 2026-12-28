"""Align meteor frames to an external base in several processes: plate solve, base check, candidates.

Same process discipline as parallel_stars: spawn, a Windows job object, a parent watchdog, and
PoolFailed for any pool-level failure so the caller can go serial. The base chart must already be
verified, so every worker aligns against the same chart.
"""
import logging
import multiprocessing
import os
import threading
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

from .parallel_stars import PoolFailed, _watch

JOB_BYTES = 1300 * 1024**2  # measured peak working set ~1.21 GB per frame (24 MP, CPU sky)
_THREAD_LIMITS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")


def _init(parent):
    import cv2
    from . import sky_segment
    threading.Thread(target=_watch, args=(parent,), daemon=True).start()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    sky_segment._gpu_failed = True  # one process owns the GPU; workers segment sky on the CPU


def _align(key, path, record, skippable=False):
    from . import external_panorama, meteor_detect, stitch_meteor
    never = lambda: False
    try:
        found = meteor_detect.detect(path)
        if skippable and not found["candidates"]:
            return key, dict(no_candidates=meteor_detect.clear_mark(found)), None  # nothing to place: skip the solve
        model, metrics, _ = external_panorama.solve(path, record, never, lambda _: None)
        candidates = stitch_meteor.locate_candidates(path, model, record["image"], never, found)
    except (ValueError, OSError) as error:
        return key, None, str(error)
    return key, (model, metrics, candidates), None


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
    """jobs: [(key, path, record, skippable)]. Returns {key: (value, None) or (None, reason)}.

    value is (model, metrics, candidates), or {"no_candidates": mark} for a skippable frame with no streaks.

    `check` raises to cancel; that is never wrapped. `done(count)` reports progress in the parent.
    """
    from .desktop_stitch import _WindowsJob
    result, procs, ok, cancelled = {}, [], False, []
    log, started = logging.getLogger(__name__), time.perf_counter()
    try:
        with (_WindowsJob() if os.name == "nt" else nullcontext()) as job:
            with _single_threaded_children():
                pool = ProcessPoolExecutor(processes, mp_context=multiprocessing.get_context("spawn"),
                                           initializer=_init, initargs=(os.getpid(),))
                pending = {pool.submit(_align, *row) for row in jobs}
                # shortcut: _processes is private; spawn starts every worker on the first submit.
                procs = list(pool._processes.values())
            try:
                if job:
                    for p in procs:
                        job.assign(SimpleNamespace(pid=p.pid, poll=lambda p=p: None if p.is_alive() else 0))
                while pending:
                    try:
                        check()
                    except BaseException:
                        cancelled.append(True)
                        raise
                    finished, pending = wait(pending, timeout=.25, return_when=FIRST_COMPLETED)
                    for future in finished:
                        key, value, reason = future.result()
                        result[key] = value, reason
                    if finished:
                        done(len(result))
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
                              or type(error).__name__ == "BrokenProcessPool"):
            reason = f"{error} (worker exit codes {[p.exitcode for p in procs]})"
            log.info("meteor alignment pool failed after %.1fs, %d processes, %d jobs; going serial: %s",
                     time.perf_counter() - started, processes, len(jobs), reason)
            raise PoolFailed(reason) from error
        raise
    log.info("meteor alignment pool: %d processes, %d jobs, %.1fs", processes, len(jobs), time.perf_counter() - started)
    return result
