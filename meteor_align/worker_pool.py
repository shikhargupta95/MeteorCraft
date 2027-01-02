"""Run jobs in worker processes that may crash: a new pool redoes only the unfinished jobs.

Workers die with the parent (a Windows job object, plus the watchdog each caller starts). A pool that
cannot start is PoolFailed, so the caller can go serial. Work that keeps crashing its worker is
WorkersCrashed: doing it in the app would end the app.
"""
import logging
import multiprocessing
import os
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from contextlib import nullcontext
from types import SimpleNamespace

from . import cores
from .i18n import tr

log = logging.getLogger(__name__)


class PoolFailed(RuntimeError):
    """The pool could not run (spawn or worker error); nothing partial is returned."""


class WorkersCrashed(RuntimeError):
    """Workers kept ending in a native fault, also on the efficiency cores."""


def _enter(mask, init, args):
    cores.pin(mask)
    init(*args)


def _native(code):
    return code is not None and (code >= 0xC0000000 or code == 3)  # NTSTATUS or abort(); a killed worker is negative


def _attempt(jobs, processes, mask, init, initargs, check, take, procs, cancelled):
    from .desktop_stitch import _WindowsJob
    ok = False
    with (_WindowsJob() if os.name == "nt" else nullcontext()) as job:
        pool = ProcessPoolExecutor(processes, mp_context=multiprocessing.get_context("spawn"),
                                   initializer=_enter, initargs=(mask, init, initargs))
        try:
            try:
                pending = {pool.submit(fn, *args): key for key, fn, args in jobs}
            finally:  # a worker may crash while jobs are still being added
                procs.extend((pool._processes or {}).values())  # shortcut: _processes is private
            if job:
                for p in procs:
                    job.assign(SimpleNamespace(pid=p.pid, poll=lambda p=p: None if p.is_alive() else 0))
            waiting = set(pending)
            while waiting:
                try:
                    check()
                except BaseException:
                    cancelled.append(True)  # a cancel may be any exception type (even an OSError)
                    raise
                finished, waiting = wait(waiting, timeout=.25, return_when=FIRST_COMPLETED)
                failed = None
                for future in finished:  # keep every finished job before reporting a failed one
                    error = future.exception()
                    if error is None:
                        take(pending[future], future.result())
                    elif failed is None or isinstance(failed, BrokenProcessPool):
                        failed = error
                if failed is not None:
                    raise failed
            ok = True
        finally:
            if not ok:
                for p in procs:
                    p.kill()
            pool.shutdown(wait=True, cancel_futures=True)


def run(jobs, processes, init, initargs=(), check=lambda: None, done=lambda count: None, suspect=lambda value: False):
    """jobs: [(key, function, args)]. Returns {key: value}. `check` raises to cancel; that is never wrapped.

    `suspect(value)` marks a job that reports its own failure: one found on the fast cores is
    repeated on the efficiency cores before it is believed.
    """
    result, unsure, plan, at, crashed = {}, set(), cores.attempts(), 0, False
    while True:
        mask, share = plan[at]
        fast = cores.is_fast(mask)
        todo = [job for job in jobs if job[0] not in result]
        if not todo:
            break

        def take(key, value):
            if fast and suspect(value):
                unsure.add(key)
            result[key] = value
            done(len(result))

        procs, cancelled = [], []
        try:
            _attempt(todo, max(1, min(len(todo), int(processes * share))), mask, init, initargs, check, take, procs, cancelled)
            continue
        except BaseException as error:
            if cancelled or not isinstance(error, Exception):
                raise
            codes = [p.exitcode for p in procs]
            reason = f"{error} (worker exit codes {codes})"
            broken = isinstance(error, BrokenProcessPool)
            crashed = crashed or any(map(_native, codes))
            if not procs or (not broken and not fast):  # nothing started, or an error a new worker would repeat
                raise PoolFailed(reason) from error
            if at + 1 == len(plan):
                if crashed:
                    raise WorkersCrashed(tr("工作进程反复崩溃，任务已停止，软件和工程不受影响。")) from error
                raise PoolFailed(reason) from error
            # An ordinary error on a fast core may itself be a fault, so it is checked on an efficiency core.
            at = at + 1 if broken else next(i for i, (m, _) in enumerate(plan) if not cores.is_fast(m))
            log.warning("worker pool failed with %d of %d jobs done; retry %d on %s: %s", len(result), len(jobs), at,
                        "fast cores" if cores.is_fast(plan[at][0]) else "efficiency cores" if plan[at][0] else "any core", reason)
            if fast and not cores.is_fast(plan[at][0]):
                cores.gave_up()
    if unsure:
        again, kept = {}, dict(result)
        slow = cores.layout()[1]
        jobs = [job for job in jobs if job[0] in unsure]
        procs, cancelled = [], []
        try:
            _attempt(jobs, max(1, min(len(jobs), processes)), slow, init, initargs, check, again.__setitem__, procs, cancelled)
        except BaseException as error:
            if cancelled or not isinstance(error, Exception):
                raise
            log.warning("could not repeat %d failed jobs on the efficiency cores: %s", len(jobs), error)
        changed = [key for key, value in again.items() if not suspect(value)]
        if changed:
            log.warning("%d jobs failed on the fast cores but passed on the efficiency cores: %s", len(changed), changed)
        result = {**kept, **again}
    return result
