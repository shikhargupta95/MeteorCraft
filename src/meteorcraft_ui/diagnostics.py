"""Best-effort software diagnostics in MeteorCraft's managed local log directory."""
from meteor_align.i18n import tr
from contextlib import contextmanager
import faulthandler
import logging
import os
from pathlib import Path
import sys
import traceback

from . import trace as recorder


def record(category, error, trace=None):
    if not os.environ.get("METEOR_CACHE_ROOT"):
        return
    try:
        from meteor_align.storage import log_event

        detail = str(error)
        if isinstance(error, BaseException):
            detail = f"{type(error).__name__}: {detail}"
        if trace is not None:
            frames = traceback.extract_tb(trace)  # the whole stack: the caller is what explains an error
            detail += "\n" + "\n".join(
                f"  {Path(frame.filename).name}:{frame.lineno} · {frame.name}" for frame in frames
            )
        if len(detail) > 8000:  # keep the message and the innermost frames, where it was raised
            detail = detail[:2000] + "\n  …\n" + detail[-6000:]
        log_event(f"[{category}] {detail}")
    except Exception:
        # Logging must not replace the original error or break the Qt event loop.
        pass


_last_stage = [None]


def stage(source, message):
    """Log a progress line once per change, so the log shows each stage and when it started."""
    if message and message != _last_stage[0]:
        _last_stage[0] = message
        logging.getLogger("meteorcraft_ui.stage").info("%s · %s", source, message)


def _native_faults():
    """Python's fault trace goes to faults.log for the whole run; a trace left by a crash is moved into the
    software log at the next start, so native crashes show which Python code they were in, together with the
    flight recorder's last events from that run."""
    from meteor_align.storage import logs_dir

    path = logs_dir() / "faults.log"
    recorder.start(path.parent)  # first: this renames the previous run's trace.log to trace.prev.log
    if path.is_file() and path.stat().st_size:
        record(tr("原生崩溃"), path.read_text(encoding="utf-8", errors="replace")[-7000:])
        tail = recorder.previous_tail(path.parent, 80)
        if tail:  # its own record, so the length cap of one cannot cut into the other
            record(tr("原生崩溃"), "last events before the crash:\n" + tail[-7000:])
    stream = path.open("w", encoding="utf-8")
    faulthandler.enable(stream, all_threads=True)
    return stream


@contextmanager
def capture_uncaught():
    previous = sys.excepthook
    faults = None
    if os.environ.get("METEOR_CACHE_ROOT"):
        try:
            faults = _native_faults()
            from . import trace_qt  # every QThread and pool job starts a traced run

            trace_qt.install()
        except (OSError, ValueError):
            pass

    def report(kind, error, trace):
        record(tr("未处理异常"), error, trace)
        previous(kind, error, trace)

    sys.excepthook = report
    try:
        yield
    finally:
        if sys.excepthook is report:
            sys.excepthook = previous
        if faults is not None:
            faulthandler.disable()
            faults.close()
            recorder.stop()
