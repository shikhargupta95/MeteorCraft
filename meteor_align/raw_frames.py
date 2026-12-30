"""Emptying developed raw TIFFs and developing them again.

An emptied ("hollow") file keeps its path, size, modification time, header and EXIF, so every saved reference
to it still holds; only the pixel data is released, as a sparse hole.
"""
import ctypes
import io
import json
import os
import shutil
import struct
import tempfile
from contextlib import suppress
from pathlib import Path

from . import raw_input
from .i18n import tr

_SPARSE, _ZERO = 0x900C4, 0x980C8  # FSCTL_SET_SPARSE, FSCTL_SET_ZERO_DATA


def _header(path):
    """What an emptied file still tells; None for anything that is not a developed TIFF."""
    import tifffile

    try:
        with tifffile.TiffFile(path) as image:
            page = image.pages[0]
            software = page.tags.valueof(305)
            if not str(software).startswith(raw_input.SOFTWARE_PREFIX):
                return None
            return dict(software=software, record=json.loads(page.tags.valueof(270)), shape=page.shape,
                        jpeg=int(page.compression) == 7, offsets=page.dataoffsets, counts=page.databytecounts)
    except (OSError, ValueError, TypeError, IndexError, struct.error, tifffile.TiffFileError):
        return None


def _emptied(path, header):
    # Neither a deflate nor a JPEG strip starts with a zero byte, on any drive, sparse or not.
    with open(path, "rb") as stream:
        stream.seek(header["offsets"][0])
        return stream.read(8) == bytes(8)


def is_hollow(path):
    header = _header(path)
    return header is not None and _emptied(path, header)


def preview(raw, limit=1600):
    """8-bit RGB of the camera's embedded JPEG: shows an emptied photo without developing it.

    The camera rendered it, so colour and crop differ slightly from the developed TIFF.
    """
    import numpy as np
    import rawpy
    from PIL import Image, ImageOps

    try:
        with rawpy.imread(str(raw)) as source:
            thumb, flip = source.extract_thumb(), source.sizes.flip
        image = (Image.open(io.BytesIO(thumb.data)) if thumb.format == rawpy.ThumbFormat.JPEG
                 else Image.fromarray(thumb.data))
        if image.getexif().get(274, 1) != 1:
            image = ImageOps.exif_transpose(image)
        elif flip in (3, 5, 6):
            image = image.transpose({3: Image.ROTATE_180, 5: Image.ROTATE_90, 6: Image.ROTATE_270}[flip])
        image.thumbnail((limit, limit))
        return np.array(image.convert("RGB"))
    except (rawpy.LibRawError, OSError) as error:
        raise ValueError(tr("无法读取 RAW 中的预览图：{v0}", v0=raw)) from error


def emptied_message():
    return tr("这张照片的像素已清除以释放空间。请改为添加原始 RAW 文件。")


def allocated(path):
    """Bytes the file takes on the drive, which is less than its size once it is hollow."""
    if os.name != "nt":
        return os.stat(path).st_size
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetCompressedFileSizeW.restype = wintypes.DWORD
    high = wintypes.DWORD()
    ctypes.set_last_error(0)
    low = kernel.GetCompressedFileSizeW(str(path), ctypes.byref(high))
    if low == 0xFFFFFFFF and ctypes.get_last_error():
        raise ctypes.WinError(ctypes.get_last_error())
    return (high.value << 32) + low


def _punch(stream, ranges):
    """Zero the ranges and release their clusters without moving the modification time."""
    if os.name != "nt":
        raise OSError("sparse files need Windows")
    import msvcrt
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.SetFileTime.argtypes = [wintypes.HANDLE] + [ctypes.c_void_p] * 3
    kernel.DeviceIoControl.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD,
                                       ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p, ctypes.c_void_p]
    handle = msvcrt.get_osfhandle(stream.fileno())
    returned = wintypes.DWORD()

    def control(code, data=None):
        if not kernel.DeviceIoControl(handle, code, data and ctypes.byref(data), ctypes.sizeof(data) if data else 0,
                                      None, 0, ctypes.byref(returned), None):
            raise ctypes.WinError(ctypes.get_last_error())

    # First, and it must stay first: -1 tells Windows not to touch the times for this handle, so a process
    # killed halfway cannot leave a new time that would read as a replaced photo.
    never = (ctypes.c_uint32 * 2)(0xFFFFFFFF, 0xFFFFFFFF)
    if not kernel.SetFileTime(handle, None, ctypes.byref(never), ctypes.byref(never)):
        raise ctypes.WinError(ctypes.get_last_error())
    control(_SPARSE)  # fails on exFAT and some network drives, before anything is lost
    for start, end in ranges:
        control(_ZERO, (ctypes.c_longlong * 2)(start, end))


def hollow(path):
    """Release the pixels of a developed TIFF and return the bytes freed.

    OSError when the drive cannot (the file is untouched); ValueError for a file that could not be rebuilt
    and checked afterwards.
    """
    header = _header(path)
    if header is None or not header["record"].get("pixels"):
        raise ValueError(tr("此文件不是可重新显影的 RAW 显影结果。"))
    if _emptied(path, header):
        return 0
    start, counts = header["offsets"][0], header["counts"]
    end = max(offset + count for offset, count in zip(header["offsets"], counts))
    if min(header["offsets"]) != start or end - start > sum(counts) + len(counts):
        raise ValueError(tr("此文件不是可重新显影的 RAW 显影结果。"))
    before = allocated(path)
    with open(path, "r+b") as stream:
        # The first strip goes first: is_hollow() looks there, so no partial state can pass as a full file.
        _punch(stream, [(start, start + counts[0]), (start, end)])
    return before - allocated(path)


def releasable(path, raw):
    """Bytes hollow() would free when the photo can certainly be rebuilt from `raw` as it is; else 0."""
    header = _header(path)
    if (header is None or header["software"] not in (raw_input.SOFTWARE, raw_input.SHADOW_SOFTWARE) or not header["record"].get("pixels")
            or _emptied(path, header) or _unchanged_raw(header, raw)
            or str(header["record"].get("engine", "")).startswith("adobe") and not raw_input._converter()):
        return 0
    return max(0, allocated(path) - header["offsets"][0])


def keep_identity(new, old):
    """Give `new` the size and time of the hollow `old` it rebuilds, so saved alignments stay valid.

    False, leaving `new` as it is, unless it is certainly the same picture from the same raw and recipe.
    """
    before, after = _header(old), _header(new)
    if before is None or after is None or not _emptied(old, before):
        return False
    stat = os.stat(old)
    same = (before["software"] == after["software"] and before["shape"] == after["shape"]
            and before["jpeg"] == after["jpeg"] and before["record"].get("pixels")
            and all(before["record"].get(key) == after["record"].get(key)
                    for key in ("raw_size", "raw_mtime_ns", "pixels"))
            # JPEG is lossy: the same input through another encoder version can decode differently.
            and (not before["jpeg"] or before["counts"] == after["counts"])
            and os.stat(new).st_size <= stat.st_size)
    if not same:
        return False
    os.truncate(new, stat.st_size)  # a slightly smaller rebuild is padded with zeros after its end
    os.utime(new, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    return True


def _unchanged_raw(header, raw):
    try:
        stat = os.stat(raw)
    except OSError:
        return tr("找不到原始 RAW 文件，无法重新显影：{v0}", v0=raw)
    record = header["record"]
    if (record.get("raw_size"), record.get("raw_mtime_ns")) != (stat.st_size, stat.st_mtime_ns):
        return tr("原始 RAW 文件已被修改，无法重新显影：{v0}", v0=raw)
    return ""


def restore(frames, progress=None, cancelled=None):
    """Develop hollow files again in place. frames: {hollow path: its raw}; files that are full are skipped.

    Returns one row per hollow file: dict(path) restored with the same size and time; dict(path, error),
    nothing published; or dict(path, changed=file): rebuilt, but not the same picture, so the caller must
    tell the user before publish_changed(). Unfinished files are left out after cancellation.
    """
    rows, groups = [], {}
    for path, raw in frames.items():
        path, raw = str(path), str(raw or "")
        header = _header(path)
        if header is None or not _emptied(path, header):
            continue
        error = _unchanged_raw(header, raw)
        if error:
            rows.append(dict(path=path, error=error))
        else:
            shadows = header["software"] == raw_input.SHADOW_SOFTWARE  # as first made, whatever the setting says
            groups.setdefault((str(Path(path).parent), header["jpeg"], shadows), {})[path] = raw
    total, done = sum(map(len, groups.values())), 0
    for (folder, jpeg, shadows), group in groups.items():
        if cancelled and cancelled():
            break
        # Developed beside the target, so publishing is a rename on one drive.
        scratch = tempfile.mkdtemp(prefix=".restore-", dir=folder)
        try:
            def report(count, _, message):
                if progress:
                    progress(done + count, total, message)

            built = {row["raw"]: row for row in raw_input.develop(
                list(group.values()), scratch, report, cancelled, shadows=shadows,
                **(dict(encoding="jpeg") if jpeg else {}))}
            for path, raw in group.items():
                made = built.get(raw)
                if made is None:
                    continue
                if "error" in made:
                    rows.append(_failed(path, made["error"]))
                    continue
                try:
                    rows.append(_publish(made["path"], path))
                except OSError as error:
                    rows.append(_failed(path, tr("无法写入显影结果：{v0}", v0=error)))
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        done += len(group)
    return rows


def _failed(path, error):
    return dict(path=path, error=tr("{name}：{error}", name=Path(path).name, error=error))


def _publish(made, path):
    if not is_hollow(path):  # filled meanwhile, by another program or import: keep that, nothing changed
        os.remove(made)
        return dict(path=path)
    if _header(made)["shape"] != _header(path)["shape"]:
        return dict(path=path, error=tr("重新显影后的尺寸与原来不同，已保留原对齐结果：{v0}", v0=path))
    if keep_identity(made, path):
        os.replace(made, path)
        return dict(path=path)
    changed = f"{path}.rebuilt"
    os.replace(made, changed)
    return dict(path=path, changed=changed)


def publish_changed(row):
    """Put a "changed" rebuild in place. The photo then has a new identity and must be aligned again."""
    os.replace(row["changed"], row["path"])


def discard_changed(row):
    with suppress(OSError):
        os.remove(row["changed"])
