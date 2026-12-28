"""Flight recorder: one line per event, written straight to disk so a native crash leaves the last events behind.

Line: seq, ms since start, thread, trace id, event name, key=value fields. A trace id names one action or job;
a child scope records its parent, so the lines before a crash show which action was live and on which thread.
Recording must never break the app: every failure here is swallowed.
"""
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
import itertools
import os
import threading
import time

LIMIT = 8_000_000  # bytes; past this the file is rotated to trace.prev.log

_lock = threading.Lock()
_ids = itertools.count(1)
_local = threading.local()
_state = {"fd": None, "dir": None, "size": 0, "seq": 0, "t0": 0.0, "last": None, "repeats": 0}


def start(directory):
    """Open trace.log in `directory`; the previous run's file is kept as trace.prev.log."""
    try:
        stop()
        directory = Path(directory)
        log, previous = directory / "trace.log", directory / "trace.prev.log"
        if log.is_file():
            os.replace(log, previous)
        # append-only, unbuffered: each line is one write that reaches the OS before the next statement runs
        _state.update(fd=os.open(log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644), dir=directory,
                      size=0, seq=0, t0=time.monotonic(), last=None, repeats=0)
        event("start", pid=os.getpid())
    except OSError:
        _state["fd"] = None


def stop():
    fd, _state["fd"] = _state["fd"], None
    if fd is not None:
        try:
            os.close(fd)
        except OSError:
            pass


def previous_tail(directory, lines=80):
    """The last events of the previous run, for the next start to put next to a native crash trace."""
    try:
        text = (Path(directory) / "trace.prev.log").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return "\n".join(text.splitlines()[-lines:])


def current():
    """Trace id active on this thread, or ''."""
    return getattr(_local, "id", "")


def adopt(trace_id):
    """Make `trace_id` this thread's current id (a worker thread continues the action that started it)."""
    _local.id = trace_id


def _text(value):
    text = str(value).replace("\n", " ")
    return text if len(text) <= 120 else text[:117] + "..."


def event(name, **fields):
    if _state["fd"] is None:
        return
    try:
        body = "%s %s %s %s" % (threading.current_thread().name, current() or "-", name,
                                " ".join("%s=%s" % (key, _text(value)) for key, value in fields.items()))
        with _lock:
            if body == _state["last"]:  # a polled call repeats the same line: count it, do not flood the file
                _state["repeats"] += 1
                return
            now = (time.monotonic() - _state["t0"]) * 1000
            lines = []
            if _state["repeats"]:
                lines.append("-  %.3f (previous line repeated %d more times)\n" % (now, _state["repeats"]))
            _state["seq"] += 1
            lines.append("%d %.3f %s\n" % (_state["seq"], now, body))
            _state["last"], _state["repeats"] = body, 0
            data = "".join(lines).encode("utf-8", "replace")
            os.write(_state["fd"], data)
            _state["size"] += len(data)
            rotate = _state["size"] > LIMIT
        if rotate:  # outside the lock: start() records its own first line
            start(_state["dir"])
    except Exception:
        pass


@contextmanager
def scope(name, **fields):
    """Run a block as one traced action: a new id (child of the thread's current one), begin and end lines."""
    parent = current()
    trace_id = "T%d" % next(_ids)
    _local.id = trace_id
    event("begin " + name, parent=parent or "-", **fields)
    failed = True
    try:
        yield trace_id
        failed = False
    finally:
        event("end " + name, failed=failed)
        _local.id = parent


def traced(function):
    """Decorator: a slot or method runs as its own traced action."""
    @wraps(function)
    def wrapper(*args, **kwargs):
        with scope(function.__qualname__):
            return function(*args, **kwargs)
    return wrapper
