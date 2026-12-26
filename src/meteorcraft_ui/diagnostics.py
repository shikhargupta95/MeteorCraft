"""Best-effort software diagnostics in MeteorCraft's managed local log directory."""
from meteor_align.i18n import tr
from contextlib import contextmanager
import logging
import os
from pathlib import Path
import sys
import traceback


def record(category, error, trace=None):
    if not os.environ.get("METEOR_CACHE_ROOT"):
        return
    try:
        from meteor_align.storage import log_event

        detail = str(error)
        if isinstance(error, BaseException):
            detail = f"{type(error).__name__}: {detail}"
        if trace is not None:
            frames = traceback.extract_tb(trace, limit=-12)
            detail += "\n" + "\n".join(
                f"  {Path(frame.filename).name}:{frame.lineno} · {frame.name}" for frame in frames
            )
        log_event(f"[{category}] {detail[:8000]}")
    except Exception:
        # Logging must not replace the original error or break the Qt event loop.
        pass


_last_stage = [None]


def stage(source, message):
    """Log a progress line once per change, so the log shows each stage and when it started."""
    if message and message != _last_stage[0]:
        _last_stage[0] = message
        logging.getLogger("meteorcraft_ui.stage").info("%s · %s", source, message)


@contextmanager
def capture_uncaught():
    previous = sys.excepthook

    def report(kind, error, trace):
        record(tr("未处理异常"), error, trace)
        previous(kind, error, trace)

    sys.excepthook = report
    try:
        yield
    finally:
        if sys.excepthook is report:
            sys.excepthook = previous
