"""Put every QThread and pooled QRunnable in the flight recorder: which jobs ran, and which action started them.

thread.start / thread.run / thread.done / thread.finished and pool.submit / pool.run / pool.done lines share a
job=N number. The run lines carry the starter's trace id and the worker thread's name.
"""
import itertools
import weakref

from PyQt5.QtCore import QRunnable, QThread, QThreadPool

from . import trace

_jobs = itertools.count(1)
_installed = False


def _wrap_run(job, group, fields):
    """Shadow `run` on this one instance so it adopts the starter's trace id (PyQt looks there first)."""
    origin = trace.current()
    own = job.__dict__.get("run")
    own = getattr(own, "_own", own)  # a restarted job: do not wrap our own wrapper again
    cls, ref = type(job), weakref.ref(job)

    def run():
        # no strong reference to the job in the closure: a cycle would change when Qt objects are destroyed
        target = ref()
        previous = trace.current()
        trace.adopt(origin)
        trace.event(group + ".run", **fields)
        failed = True
        try:
            result = own() if own else cls.run(target)
            failed = False
            return result
        finally:
            trace.event(group + ".done", failed=failed, **fields)
            trace.adopt(previous)

    run._own = own
    job.run = run


def install():
    """Patch QThread.start and QThreadPool.start once; recording failures never reach the caller."""
    global _installed
    if _installed:
        return
    thread_start, pool_start = QThread.start, QThreadPool.start

    def start_thread(thread, *args, **kwargs):
        try:
            parent = thread.parent()  # tells apart the many users of one worker class
            fields = {"kind": type(thread).__name__, "job": next(_jobs),
                      "owner": type(parent).__name__ if parent is not None else "-"}
            _wrap_run(thread, "thread", fields)
            latest = thread.__dict__.get("_trace_job")
            if latest is None:  # connect once per instance, however often it is restarted
                latest = thread._trace_job = {}
                thread.finished.connect(lambda: trace.event("thread.finished", **latest))
            latest.update(fields)
            trace.event("thread.start", **fields)
        except Exception:
            pass
        return thread_start(thread, *args, **kwargs)

    def start_pooled(pool, job, *args, **kwargs):
        try:
            if isinstance(job, QRunnable):  # the plain-callable overload passes through untouched
                fields = {"kind": type(job).__name__, "job": next(_jobs)}
                _wrap_run(job, "pool", fields)
                trace.event("pool.submit", **fields)
        except Exception:
            pass
        return pool_start(pool, job, *args, **kwargs)

    QThread.start, QThreadPool.start = start_thread, start_pooled
    _installed = True
