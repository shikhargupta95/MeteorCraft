"""Start the app in a child process and start it again after a native crash, with the project it had open."""
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SESSION = "METEORCRAFT_SESSION_FILE"  # the app keeps the path of its open project here
REOPEN = "METEORCRAFT_REOPEN"
QUICK_SECONDS = 60
QUICK_LIMIT = 2


def native_crash(code):
    """An NTSTATUS error or abort(), but not Ctrl+C or a forced close from Task Manager (exit code 1)."""
    code &= 0xFFFFFFFF
    return code == 3 or code >= 0xC0000000 and code != 0xC000013A


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if os.name != "nt" or SESSION in os.environ or "--check" in argv:
        from .bootstrap import main as start
        return start(argv)
    handle, name = tempfile.mkstemp(prefix="meteorcraft-session-", suffix=".txt")
    os.close(handle)
    environment, quick = {**os.environ, SESSION: name}, 0
    environment.pop(REOPEN, None)
    try:
        while True:
            started = time.monotonic()
            child = subprocess.Popen([sys.executable, *sys.orig_argv[1:]], env=environment)
            try:
                import ctypes
                ctypes.windll.user32.AllowSetForegroundWindow(child.pid)
            except (OSError, AttributeError):
                pass
            code = child.wait()
            if not native_crash(code):
                return code
            quick = quick + 1 if time.monotonic() - started < QUICK_SECONDS else 0
            if quick >= QUICK_LIMIT:
                return code - (1 << 32) if code >= 1 << 31 else code  # sys.exit() turns a larger number into -1
            environment[REOPEN] = "1"
    finally:
        Path(name).unlink(missing_ok=True)
