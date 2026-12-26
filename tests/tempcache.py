"""Where tests put project data: never inside the repository, which is the default product cache root."""

import atexit
import os
import shutil
import tempfile
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=None)
def _temporary():
    path = tempfile.mkdtemp(prefix="mc-tests-")
    atexit.register(shutil.rmtree, path, True)
    return path


def cache_root():
    """METEORCRAFT_TEST_CACHE_ROOT if set, else one temporary directory per process."""
    path = Path(os.environ.get("METEORCRAFT_TEST_CACHE_ROOT") or _temporary()).resolve()
    path.mkdir(parents=True, exist_ok=True)
    return path
