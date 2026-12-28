"""Remember where the user last opened a project and where they last picked source photos."""

from pathlib import Path

from PyQt5.QtCore import QSettings

from meteor_align.storage import settings_home

PROJECT, SOURCE = "project", "source"


def _settings():
    return QSettings(str(settings_home() / "folders.ini"), QSettings.IniFormat)


def start_folder(kind, fallback=""):
    """The folder last used for `kind`, or `fallback` when none is saved or it no longer exists."""
    saved = _settings().value(kind, "")
    return str(saved) if saved and Path(str(saved)).is_dir() else str(fallback)


def remember(kind, chosen):
    """Save the folder of a chosen file, or the chosen folder itself."""
    if not chosen:
        return
    path = Path(chosen)
    settings = _settings()
    settings.setValue(kind, str(path if path.is_dir() else path.parent))
    settings.sync()
