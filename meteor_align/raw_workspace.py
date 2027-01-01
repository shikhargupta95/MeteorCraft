"""The user's folder for developed raw photos, and the disk space it needs."""

import json
import os
import shutil
import uuid
from pathlib import Path

from . import raw_frames, storage
from .i18n import tr
from .project import save_project
from .raw_input import JPEG, TIFF16

# Kept free after writing: on the Windows drive, stitching work and the page file need room too.
RESERVE = 2048 * storage.MIB
ADOBE_EXE = "Adobe DNG Converter.exe"


def _record():
    try:
        value = json.loads((storage.settings_home() / "raw-folder.json").read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def _write(**changes):
    # Not save_config: it refuses while a task runs, and the folder is chosen during imports.
    save_project(storage.settings_home() / "raw-folder.json", {**_record(), **changes})


def fix_shadows():
    """Whether new developments remove the purple cast from dark areas. Off unless the user turned it on."""
    return bool(_record().get("fix_shadows", False))


def set_fix_shadows(enabled):
    _write(fix_shadows=bool(enabled))


def saved_folder():
    """The remembered choice, whether or not its drive is connected."""
    path = _record().get("folder")
    return Path(path) if isinstance(path, str) and path else None


def first_start():
    """True until a folder is chosen or the choice is postponed."""
    record = _record()
    return not record.get("folder") and not record.get("postponed")


def postpone():
    _write(postponed=True)


def working_folder():
    """The chosen folder as a Path, or None when none is chosen or it is not available now."""
    path = saved_folder()
    return path if path is not None and os.path.isdir(path) else None


def set_working_folder(path):
    """Validate (existing, writable, local TIFFs fit) and remember. Raises ValueError with a translated reason."""
    path = Path(path)
    if not path.is_absolute():
        raise ValueError(tr("请填写完整的文件夹路径。"))
    if not os.path.isdir(path):
        raise ValueError(tr("文件夹不存在：{path}", path=path))
    if path.resolve().is_relative_to(storage.cache_root().resolve()):
        raise ValueError(tr("不能使用软件缓存目录：其中的文件会被自动清理。"))
    probe = path / f".meteorcraft-write-{uuid.uuid4().hex}"
    try:
        # Not tempfile: on Windows it retries for a very long time in a folder that denies writing.
        with probe.open("xb") as stream:
            stream.write(b"0")
        probe.unlink()
    except OSError as error:
        raise ValueError(tr("无法在该文件夹中写入文件：{path}", path=path)) from error
    try:
        _write(folder=str(path))
    except OSError as error:
        raise ValueError(tr("无法保存文件夹设置：{error}", error=error)) from error


def _is_converter(path):
    """The only executable a setting may name."""
    path = Path(path)
    return path.is_absolute() and path.name.casefold() == ADOBE_EXE.casefold() and os.path.isfile(path)


def adobe_enabled():
    return _record().get("adobe_enabled") is not False


def adobe_converter():
    """Path of a usable 'Adobe DNG Converter.exe' for files LibRaw cannot read, or None.

    None when the user chose LibRaw only; otherwise the path the user provided, else the standard install.
    """
    if not adobe_enabled():
        return None
    standard = Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Adobe" / "Adobe DNG Converter" / ADOBE_EXE
    for path in (_record().get("adobe_path"), standard):
        if isinstance(path, (str, Path)) and _is_converter(path):
            return Path(path)
    return None


def set_adobe_converter(enabled, path=None):
    """Remember the choice; `path` None keeps the earlier one. Raises ValueError with a translated reason."""
    changes = dict(adobe_enabled=bool(enabled))
    if path is not None:
        if not _is_converter(path):
            raise ValueError(tr("请选择名为 {name} 的现有程序文件。", name=ADOBE_EXE))
        changes["adobe_path"] = str(path)
    try:
        _write(**changes)
    except OSError as error:
        raise ValueError(tr("无法保存转换器设置：{error}", error=error)) from error


def meteor_encoding():
    """How raw meteor frames are stored: raw_input.TIFF16 (default) or JPEG. Base photos are always TIFF16."""
    return JPEG if _record().get("meteor_encoding") == JPEG else TIFF16


def set_meteor_encoding(encoding):
    """Remember the choice. Raises ValueError with a translated reason."""
    try:
        _write(meteor_encoding=JPEG if encoding == JPEG else TIFF16)
    except OSError as error:
        raise ValueError(tr("无法保存流星帧格式设置：{error}", error=error)) from error


def free_bytes(folder):
    """Free bytes on the drive that holds, or would hold, `folder`; None when it cannot be read."""
    for path in (Path(folder), *Path(folder).parents):
        try:
            if os.path.exists(path):
                return shutil.disk_usage(path).free
        except OSError:
            break
    return None


def used_bytes(folder):
    """Drive space the files in `folder` take; an emptied photo takes much less than its size."""
    total = 0
    for directory, _, names in os.walk(folder):
        for name in names:
            try:
                total += raw_frames.allocated(os.path.join(directory, name))
            except OSError:
                continue
    return total


def space_report(required, folder):
    """dict(required, free, reserve, enough): bytes; `enough` keeps `reserve` free after writing `required`."""
    free = free_bytes(folder) or 0
    return dict(required=required, free=free, reserve=RESERVE, enough=free >= required + RESERVE)
