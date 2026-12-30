"""The user's folder for developed raw photos, and the disk space it needs."""


def working_folder():
    """The chosen folder as a Path, or None when none is chosen or it is not available now."""
    raise NotImplementedError


def set_working_folder(path):
    """Validate (existing, writable, local TIFFs fit) and remember. Raises ValueError with a translated reason."""
    raise NotImplementedError


def space_report(required, folder):
    """dict(required, free, reserve, enough): bytes; `enough` keeps `reserve` free after writing `required`."""
    raise NotImplementedError
