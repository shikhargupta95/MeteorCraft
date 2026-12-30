"""Choose the raw working folder and confirm its disk use."""


def ensure_working_folder(window):
    """The chosen folder, asking for one when there is none. None when the user declines."""
    raise NotImplementedError


def confirm_space(window, count, required, folder):
    """Show what developing `count` raws needs against the free space. True to go on; too little space warns first."""
    raise NotImplementedError
