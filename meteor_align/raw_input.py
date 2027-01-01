"""Develop camera raw files (and unpack JPG photos) into the TIFF photos the rest of the app reads.

LibRaw develops everything, in worker processes. A file it cannot decode (Nikon High Efficiency NEF) is first
converted to a temporary lossless DNG by Adobe DNG Converter, when the user has one.
No lens correction is applied. Every frame gets the same treatment: camera white balance, no auto brightness.
"""
import hashlib
import io
import json
import logging
import os
import shutil
import struct
import subprocess
import tempfile
import threading
from contextlib import suppress
from pathlib import Path

from .i18n import tr

RAW_SUFFIXES = frozenset((".nef", ".cr2", ".cr3", ".arw", ".dng"))
# The TIFF Software tag: an editor that re-exports the photo replaces it, so it marks uncorrected pixels.
SOFTWARE_PREFIX = "MeteorCraft raw develop"
# Raise the number when the pixels of a developed TIFF would change.
SOFTWARE = SOFTWARE_PREFIX + " 1"
SHADOW_SOFTWARE = SOFTWARE_PREFIX + " 2"  # with the shadow correction
JPEG_SUFFIXES = frozenset((".jpg", ".jpeg"))
# Not SOFTWARE_PREFIX: a camera may have corrected the lens, and a JPG's TIFF is never emptied or rebuilt.
JPEG_SOFTWARE = "MeteorCraft JPEG import 1"
# TIFF16 is the only encoding a base photo may have. JPEG, inside a .tif, is for meteor frames alone.
TIFF16, JPEG = "tiff16", "jpeg"
_SUFFIX = {TIFF16: ".tif", JPEG: "-jpeg.tif"}
_JPEG_QUALITY = 95
_BYTES_PER_PIXEL = 42  # measured peak of one worker: 27 per pixel with the shadow correction, plus room
_CONVERSIONS = 4       # parallel Adobe conversions; 1 in 80 then ends without a DNG, so each gets a second try
_CONVERT_SECONDS = 300
_UNSUPPORTED_NEF = (13, 14)  # Nikon High Efficiency and High Efficiency*
# Shadow correction. A multiple of both the Bayer period at half size and the sampling stride.
_BLOCK, _STRIDE = 66, 3
_KNEE, _TOP = 4096.0, 8192.0  # linear 16-bit: subtracted in full below the knee, never at or above the top
_threads = 1


def is_raw(path):
    """By file name only."""
    return Path(path).suffix.lower() in RAW_SUFFIXES


def is_jpeg(path):
    return Path(path).suffix.lower() in JPEG_SUFFIXES


def needs_tiff(path):
    """True for a photo the app reads only through a TIFF made by develop()."""
    return is_raw(path) or is_jpeg(path)


def _open_jpeg(path):
    from PIL import Image

    try:
        image = Image.open(path)
    except Image.DecompressionBombError as error:
        raise ValueError(tr("此 JPG 的像素过多，无法导入。请改用 TIFF。")) from error
    except (OSError, SyntaxError) as error:
        raise ValueError(tr("无法读取此 JPG：文件已损坏或不完整。")) from error
    if image.format not in ("JPEG", "MPO") or image.mode not in ("RGB", "L"):  # MPO: a camera JPG with a preview
        image.close()
        raise ValueError(tr("不支持此 JPG：需要 RGB 或灰度 JPEG。"))
    return image


def _decode_jpeg(path):
    """Upright 8-bit RGB pixels, colour profile, IFD0, Exif IFD, and whether width and height swapped."""
    import numpy as np
    from PIL import ImageOps

    with _open_jpeg(path) as image:
        try:
            rotated = image.getexif().get(274) in (5, 6, 7, 8)
            pixels = np.array(ImageOps.exif_transpose(image).convert("RGB"))
        except (OSError, SyntaxError) as error:
            raise ValueError(tr("无法读取此 JPG：文件已损坏或不完整。")) from error
        profile = image.info.get("icc_profile") if image.mode == "RGB" else None  # a grey profile cannot tag RGB
        blob = image.info.get("exif", b"")[6:]  # after "Exif\0\0": a TIFF structure, like a raw's
    top, exif = {}, {}
    try:
        top = _ifd(io.BytesIO(blob))
        if 34665 in top:
            exif = _ifd(io.BytesIO(blob), top[34665], 34665)
    except (OSError, KeyError, TypeError, ValueError, SyntaxError, struct.error):
        pass  # EXIF is extra
    return pixels, profile or _srgb_profile(), top, exif, rotated


def _converter():
    try:
        from .raw_workspace import adobe_converter
    except ImportError:
        return None
    return adobe_converter()


def _ifd(stream, offset=None, group=None):
    """One directory of a TIFF structure; IFD0 by default. Offsets are relative to the stream's start."""
    from PIL.TiffImagePlugin import ImageFileDirectory_v2

    stream.seek(0)
    directory = ImageFileDirectory_v2(stream.read(8), group=group)
    stream.seek(directory.next if offset is None else offset)
    directory.load(stream)
    return directory


def _boxes(data):
    """(type, payload) of the ISO media boxes in `data`."""
    at = 0
    while at + 8 <= len(data):
        size, kind, head = int.from_bytes(data[at:at + 4], "big"), data[at + 4:at + 8], 8
        if size == 1:
            size, head = int.from_bytes(data[at + 8:at + 16], "big"), 16
        if size < head:
            return
        yield kind, data[at + head:at + size]
        at += size


def _cr3_blocks(stream):
    """Canon CR3 keeps IFD0 in box CMT1 and the Exif IFD in CMT2, each a small TIFF of its own."""
    stream.seek(0)
    while len(header := stream.read(8)) == 8:
        size, kind, head = int.from_bytes(header[:4], "big"), header[4:], 8
        if size == 1:
            size, head = int.from_bytes(stream.read(8), "big"), 16
        if size < head:
            break
        if kind != b"moov":
            stream.seek(size - head, 1)
            continue
        for kind, payload in _boxes(stream.read(size - head)):
            if kind == b"uuid":
                return dict(_boxes(payload[16:]))
        break
    return {}


def _metadata(path):
    """(IFD0, Exif IFD, Nikon maker note) of a raw; empty where the file does not say."""
    top, exif, nikon = {}, {}, {}
    try:
        with open(path, "rb") as stream:
            if stream.read(8)[4:] == b"ftyp":
                blocks = _cr3_blocks(stream)
                top = _ifd(io.BytesIO(blocks[b"CMT1"]))
                exif = _ifd(io.BytesIO(blocks[b"CMT2"]), group=34665)
            else:
                top = _ifd(stream)
                if 34665 in top:
                    exif = _ifd(stream, top[34665], 34665)
                note = exif.get(37500, b"")
                if note[:6] == b"Nikon\0":
                    nikon = _ifd(io.BytesIO(note[10:]))
    except (OSError, KeyError, TypeError, ValueError, SyntaxError, struct.error):
        pass  # EXIF is extra: whether the file develops is LibRaw's answer
    return top, exif, nikon


def _truncated(path):
    """A TIFF-based raw whose image data runs past the end: LibRaw fills the missing part without an error."""
    try:
        size = os.path.getsize(path)
        with open(path, "rb") as stream:
            if stream.read(2) not in (b"II", b"MM"):
                return False  # CR3: LibRaw reports it
            pending, seen = [None], set()
            while pending:
                offset = pending.pop()
                if offset in seen:
                    continue
                seen.add(offset)
                directory = _ifd(stream, offset)
                for start, count in ((273, 279), (324, 325)):
                    if start in directory and count in directory:
                        ends = map(sum, zip(_values(directory[start]), _values(directory[count])))
                        if max(ends, default=0) > size:
                            return True
                pending += _values(directory.get(330, ()))
                if directory.next:
                    pending.append(directory.next)
    except (OSError, KeyError, TypeError, ValueError, SyntaxError, struct.error):
        pass  # a layout this cannot walk is not proof of truncation: LibRaw decides
    return False


def _values(value):
    return value if isinstance(value, tuple) else (value,)


def _high_efficiency(path):
    """Nikon names the compression in maker note tag 0x93, newer bodies at byte 10 of tag 0x51."""
    nikon = _metadata(path)[2]
    info = nikon.get(0x51)
    if isinstance(info, bytes) and len(info) >= 12:
        return struct.unpack_from("<H", info, 10)[0] in _UNSUPPORTED_NEF
    return nikon.get(0x93) in _UNSUPPORTED_NEF


def _no_converter(high_efficiency):
    if high_efficiency and not _converter():
        return tr("不支持此 NEF 的压缩方式（尼康高效压缩 High Efficiency）。安装 Adobe DNG Converter 或在“设置”中启用后，"
                  "MeteorCraft 会自动使用它；也可自行转为无损 DNG（不加镜头校正），或改用无损压缩拍摄。")
    if _converter():
        return tr("无法显影此文件：文件已损坏，或 LibRaw 无法识别此格式。可尝试自行转为无损 DNG（不加镜头校正）或导出为 TIFF。")
    return tr("无法显影此文件：压缩方式不受支持，或文件已损坏。安装 Adobe DNG Converter 或在“设置”中启用后，"
              "MeteorCraft 会自动使用它；也可自行转为无损 DNG（不加镜头校正）或导出为 TIFF。")


def _crop(sizes):
    """(left, top, width, height) of the camera's default crop in LibRaw's unrotated output; else all of it."""
    left, top = sizes.crop_left_margin - sizes.left_margin, sizes.crop_top_margin - sizes.top_margin
    width, height = sizes.crop_width, sizes.crop_height
    if width and height and left >= 0 and top >= 0 and left + width <= sizes.width and top + height <= sizes.height:
        return left, top, width, height
    return 0, 0, sizes.width, sizes.height


def raw_info(path):
    """Header only: dict(width, height, bit_depth=16) of the upright developed photo.

    A file that needs Adobe DNG Converter also has dng_bytes, the room its temporary DNG takes.
    Raises ValueError with a translated reason when the file cannot be developed.
    """
    if is_jpeg(path):
        with _open_jpeg(path) as image:
            width, height = image.size
            if image.getexif().get(274) in (5, 6, 7, 8):
                width, height = height, width
        return dict(width=width, height=height, bit_depth=8)
    import rawpy

    high_efficiency = Path(path).suffix.lower() == ".nef" and _high_efficiency(path)
    if high_efficiency and not _converter():
        raise ValueError(_no_converter(True))
    try:
        if _truncated(path):
            raise ValueError(tr("RAW 文件不完整，可能是复制或下载中断，请重新从相机或备份复制。"))
        with rawpy.imread(str(path)) as raw:
            sizes = raw.sizes  # anything else of LibRaw's decodes the whole file
    except (rawpy.LibRawError, OSError) as error:
        raise ValueError(_no_converter(False)) from error
    width, height = _crop(sizes)[2:]
    if sizes.flip in (5, 6):
        width, height = height, width
    info = dict(width=width, height=height, bit_depth=16)
    if high_efficiency:
        info["dng_bytes"] = width * height * 2 + (4 << 20)
    return info


def estimated_bytes(info, encoding=TIFF16):
    """Upper bound of the developed TIFF's size on disk, with its temporary DNG when one is needed."""
    # A camera JPG is already 8-bit: storing it as JPEG again would only lose more.
    jpeg = encoding == JPEG and info.get("bit_depth", 16) > 8
    pixels = info["width"] * info["height"] * 3 * (1 if jpeg else info.get("bit_depth", 16) // 8)
    return pixels + pixels // 1000 + (1 << 20) + info.get("dng_bytes", 0)  # deflate can grow noise slightly


def developed_path(raw, folder, shadows=None, encoding=TIFF16):
    """Where `raw` is developed to: stable, and distinct for equal names from different folders."""
    raw = Path(raw).resolve()
    digest = hashlib.sha1(os.path.normcase(str(raw)).encode("utf-8", "surrogatepass")).hexdigest()[:8]
    if is_jpeg(raw):  # an imported JPG has one form only
        return Path(folder) / f"{raw.stem}-{digest}.tif"
    shadow = "-shadow" if _shadows(shadows) else ""  # its own file: projects using the other keep theirs
    return Path(folder) / f"{raw.stem}-{digest}{shadow}{_SUFFIX[encoding]}"


def _shadows(choice):
    """The user's setting unless the caller already knows."""
    if choice is not None:
        return choice
    from .raw_workspace import fix_shadows

    return fix_shadows()


def _tag(path, code):
    import tifffile

    try:
        with tifffile.TiffFile(path) as image:
            value = image.pages[0].tags.valueof(code)
    except (OSError, ValueError, IndexError, struct.error, tifffile.TiffFileError):
        return ""
    return value if isinstance(value, str) else ""


def is_developed(path):
    """True for a TIFF written by develop(): its lens distortion is uncorrected."""
    return _tag(path, 305).startswith(SOFTWARE_PREFIX)


def is_converted(path):
    """True for any TIFF written by develop(), from a raw or a JPG."""
    return is_developed(path) or _tag(path, 305) == JPEG_SOFTWARE


def _record(path):
    try:
        record = json.loads(_tag(path, 270))
    except ValueError:
        return {}
    return record if isinstance(record, dict) else {}


def is_jpeg_frame(path):
    """True for a developed meteor frame stored as JPEG; it must never be a base or Hα photo."""
    import tifffile

    try:
        with tifffile.TiffFile(path) as image:
            page = image.pages[0]
            return page.compression == 7 and str(page.tags.valueof(305, "")).startswith(SOFTWARE_PREFIX)
    except (OSError, ValueError, IndexError, struct.error, tifffile.TiffFileError):
        return False


def raw_identity(path):
    """What two developed TIFFs of one raw share, in either encoding; None for any other file.

    Fixed-size raws can share a size and a coarse file time, so the capture time counts too.
    """
    import tifffile

    if not is_developed(path):
        return None
    record = _record(path)
    try:
        with tifffile.TiffFile(path) as image:
            exif = image.pages[0].tags.valueof("ExifTag") or {}
        return (record["raw_size"], record["raw_mtime_ns"], exif.get("DateTimeOriginal"),
                exif.get("SubsecTimeOriginal"))
    except (OSError, KeyError, ValueError, struct.error, tifffile.TiffFileError):
        return None


def made_from(target, raw, shadows=None):
    """True when the TIFF at `target` holds this exact raw file, developed by the current recipe."""
    from . import raw_frames

    expected = JPEG_SOFTWARE if is_jpeg(raw) else SHADOW_SOFTWARE if _shadows(shadows) else SOFTWARE
    if _tag(target, 305) != expected or raw_frames.is_hollow(target):
        return False
    record = _record(target)
    try:
        stat = os.stat(raw)
    except OSError:
        return False
    return record.get("raw_size") == stat.st_size and record.get("raw_mtime_ns") == stat.st_mtime_ns


def current_path(raw, folder, encoding=TIFF16, shadows=None):
    """The developed TIFF that answers a request for `encoding`, or None when `raw` must be developed.

    It must come from this exact raw file and the current recipe. A request for JPEG may be answered by a
    TIFF16, never the other way round. How it was decoded does not count: a TIFF stays current when Adobe
    DNG Converter is added or removed.
    """
    for kind in dict.fromkeys((encoding, TIFF16)):
        target = developed_path(raw, folder, shadows, kind)
        if made_from(target, raw, shadows):
            return target
    return None


def is_current(raw, folder, shadows=None, encoding=TIFF16):
    """True when current_path has an answer; that need not be developed_path of the same encoding."""
    return current_path(raw, folder, encoding, shadows) is not None


def _srgb_profile():
    from PIL import ImageCms

    profile = bytearray(ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
    # LittleCMS stamps the creation time; frames developed at different moments must carry one profile.
    profile[24:36] = struct.pack(">6H", 2000, 1, 1, 0, 0, 0)
    profile[84:100] = bytes(16)
    return bytes(profile)


def _text(value):
    return str(value or "").strip("\0 ")


def _exif(source, lens, other, size, rotated):
    """The Exif IFD of the developed TIFF, from the raw's own tags; LibRaw fills what they lack."""
    from PIL.TiffImagePlugin import ImageFileDirectory_v2, IFDRational
    from .working_image import CAPTURE_TAGS

    top, exif, nikon = source
    result = ImageFileDirectory_v2(group=34665)
    for code in CAPTURE_TAGS:
        for directory in (exif, top):  # DNG and other TIFF/EP files may keep them in IFD0
            if code in directory:
                value = directory[code]
                if isinstance(value, str):
                    value = _text(value)
                if value != "":
                    result.tagtype[code] = directory.tagtype[code]
                    result[code] = value
                    break
    fallbacks = {
        42033: (2, _text(top.get(50735)) or _text(nikon.get(0x1d))),
        42036: (2, _text(lens.model)),
        37386: (5, IFDRational(round(other.focal_length * 10), 10) if other.focal_length > 0 else ""),
        36867: (2, other.timestamp.strftime("%Y:%m:%d %H:%M:%S") if other.timestamp.year > 1980 else ""),
    }
    for code, (kind, value) in fallbacks.items():
        if code not in result and value != "":
            result.tagtype[code] = kind
            result[code] = value
    if rotated and 41486 in result and 41487 in result:
        result[41486], result[41487] = result[41487], result[41486]
    result[40961] = 1  # sRGB
    for code, value in zip((40962, 40963), size):
        result.tagtype[code] = 4
        result[code] = value
    return result


def _means(values, block):
    """float32 means of `values` over block x block cells; edge values fill the partial last row and column."""
    import cv2

    rows, columns = -(-values.shape[0] // block), -(-values.shape[1] // block)
    padded = cv2.copyMakeBorder(values, 0, rows * block - values.shape[0], 0, columns * block - values.shape[1],
                                cv2.BORDER_REPLICATE)
    return cv2.resize(padded.astype("float32"), (columns, rows), interpolation=cv2.INTER_AREA)


def _lift_shadows(raw, pixels):
    """Remove the colour cast of clipped noise from the unrotated, uncropped, gamma-encoded render, in place.

    LibRaw clips every sample below the black level to zero before white balance, so noise that should average
    out stays as light, and white balance turns it purple in the darkest areas. A half-size render with the
    black level at zero keeps those samples and gives the true mean colour of each block; a pedestal that white
    balance turns into one grey goes into the mosaic first, so that the colour matrix cannot clip either. What the clipped render
    has above that mean is subtracted in linear light, smoothly, and only from dark pixels.
    """
    import cv2
    import numpy as np
    import rawpy

    if raw.raw_type != rawpy.RawType.Flat:
        return  # already demosaiced
    mosaic, colors, black = raw.raw_image_visible, raw.raw_colors_visible, raw.black_level_per_channel
    floor = np.array(black, mosaic.dtype)[colors]
    height, width = mosaic.shape
    below = _means((mosaic < floor).view(np.uint8), _BLOCK) > 0.005
    if not below.any():
        return
    options = dict(half_size=True, use_camera_wb=True, no_auto_bright=True, adjust_maximum_thr=0,
                   output_color=rawpy.ColorSpace.sRGB, gamma=(1, 1), output_bps=16, user_flip=0,
                   user_black=0, user_cblack=[0, 0, 0, 0])
    gain = np.array(raw.camera_whitebalance, np.float64)
    gain[3] = gain[3] or gain[1]
    lift = np.zeros(4) if gain.min() <= 0 else min(black) * (gain.max() / gain - 1)
    lift = np.rint(lift).astype(mosaic.dtype)[colors]
    mosaic += np.minimum(lift, np.iinfo(mosaic.dtype).max - mosaic)
    signed = raw.postprocess(**options)
    mosaic[...] = floor + lift  # a black frame renders as the offset left in `signed`
    offset = np.median(raw.postprocess(**options)[::16, ::16].reshape(-1, 3), axis=0)
    del floor, lift
    scale = (raw.white_level - min(black)) / raw.white_level  # a lower black level widens LibRaw's range

    code = np.arange(65536, dtype=np.float32) / 65535
    linear = (np.where(code <= 0.04045, code / 12.92, ((code + 0.055) / 1.055) ** 2.4) * 65535).astype(np.float32)
    level = np.arange(int(_TOP) * 4 + 1) / (4 * 65535)  # quarter steps: finer than any 16-bit shadow code
    encode = np.rint(np.where(level <= 0.0031308, level * 12.92,
                              1.055 * level ** (1 / 2.4) - 0.055) * 65535).astype(np.uint16)

    def weight(values):
        return np.clip((_TOP - values) / (_TOP - _KNEE), 0, 1)

    signed = (signed.astype(np.float32) - offset.astype(np.float32)) / np.float32(scale)
    # Stars and anything else bright stay out of both means: the two renders resolve them differently, and
    # that difference would be taken from the sky around them as a dark halo.
    dark = cv2.erode((signed.max(2) < _KNEE).view(np.uint8), np.ones((5, 5), np.uint8))
    rows, columns = below.shape
    side = _BLOCK // _STRIDE
    share = _means(dark, _BLOCK // 2)[:rows, :columns]
    used = dark[np.ix_(np.arange(0, height, _STRIDE) // 2, np.arange(0, pixels.shape[1], _STRIDE) // 2)]
    used = np.pad(used, ((0, rows * side - used.shape[0]), (0, columns * side - used.shape[1])))
    used = used.reshape(rows, side, columns, side).swapaxes(1, 2).reshape(rows, columns, -1)
    count = used.sum(2, dtype=np.float32)
    for channel in range(3):
        target = _means(signed[..., channel] * dark, _BLOCK // 2)[:rows, :columns] / np.maximum(share, 1e-9)
        sample = pixels[::_STRIDE, ::_STRIDE, channel]
        sample = np.pad(sample, ((0, rows * side - sample.shape[0]), (0, columns * side - sample.shape[1])), "edge")
        cells = linear[sample].reshape(rows, side, columns, side).swapaxes(1, 2).reshape(rows, columns, -1)
        mean = (cells * used).sum(2) / np.maximum(count, 1)
        need = below & (count >= side) & (mean > target)
        if not need.any():
            continue
        cells, mask, number = cells[need], used[need], count[need]
        weights = weight(cells)
        # Never aim at zero: a channel without light would take an unbounded subtraction.
        target = np.maximum(target, 0.02 * mean)[need]
        low, high = np.zeros(len(cells), np.float32), np.full(len(cells), _TOP, np.float32)
        for _ in range(13):  # bisection: the block's mean falls as more is subtracted
            middle = (low + high) / 2
            over = (np.maximum(cells - middle[:, None] * weights, 0) * mask).sum(1) / number > target
            low, high = np.where(over, middle, low), np.where(over, high, middle)
        amount = np.zeros((rows, columns), np.float32)
        amount[need] = (low + high) / 2
        amount = cv2.resize(amount, (columns * _BLOCK, rows * _BLOCK), interpolation=cv2.INTER_LINEAR)[:height, :width]
        for top in range(0, height, 256):
            plane, part = pixels[top:top + 256, :, channel], amount[top:top + 256]
            values = linear[plane]
            change = (part > 0) & (values < _TOP)
            values = values[change]
            values = np.maximum(values - part[change] * weight(values), 0)
            plane[change] = encode[np.rint(values * 4).astype(np.intp)]


def _decode(path, shadows=False):
    """Upright 16-bit sRGB pixels, with LibRaw's lens, shot data and rotation."""
    import numpy as np
    import rawpy

    with rawpy.imread(str(path)) as raw:
        raw.unpack()
        sizes = raw.sizes
        pixels = raw.postprocess(use_camera_wb=True, no_auto_bright=True, adjust_maximum_thr=0,
                                 output_color=rawpy.ColorSpace.sRGB, gamma=(2.4, 12.92), output_bps=16, user_flip=0)
        if shadows:
            _lift_shadows(raw, pixels)
        lens, other = raw.lens, raw.other
    left, top, width, height = _crop(sizes)
    pixels = pixels[top:top + height, left:left + width]
    pixels = np.ascontiguousarray(np.rot90(pixels, {3: 2, 5: 1, 6: -1}.get(sizes.flip, 0)))
    if pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError(tr("输入格式不支持：需要 RGB TIFF"))
    return pixels, lens, other, sizes.flip in (5, 6)


def _convert(converter, raw, folder):
    """The raw as a lossless DNG in `folder`. The converter's exit code is not trusted."""
    dng = Path(folder) / (Path(raw).stem + ".dng")
    try:
        subprocess.run([str(converter), "-c", "-p0", "-d", str(folder), str(Path(raw).resolve())],
                       stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), timeout=_CONVERT_SECONDS)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ValueError(tr("Adobe DNG Converter 无法转换此文件。")) from error
    if not dng.is_file():
        raise ValueError(tr("Adobe DNG Converter 无法转换此文件。"))
    return dng


def _decode_converted(converter, raw, scratch, shadows):
    import rawpy

    with tempfile.TemporaryDirectory(dir=scratch, ignore_cleanup_errors=True) as folder:
        try:
            return _decode(_convert(converter, raw, folder), shadows)
        except rawpy.LibRawError as error:
            raise ValueError(tr("Adobe DNG Converter 无法转换此文件。")) from error


def _write_jpeg(photo, target, part):
    from datetime import datetime
    from types import SimpleNamespace
    from .working_image import _write_srgb_tiff

    before = os.stat(photo)
    pixels, profile, top, exif, rotated = _decode_jpeg(photo)
    height, width = pixels.shape[:2]
    names = [(code, "s", 0, _text(top.get(code)).encode("utf-8"), False) for code in (271, 272)]
    record = dict(raw_size=before.st_size, raw_mtime_ns=before.st_mtime_ns, engine="jpeg")
    nothing = SimpleNamespace(model="", focal_length=0, timestamp=datetime(1970, 1, 1))  # LibRaw's fallbacks
    with open(part, "w+b") as stream:
        _write_srgb_tiff(stream, pixels, profile, [row for row in names if row[3]],
                         _exif((top, exif, {}), nothing, nothing, (width, height), rotated), record,
                         software=JPEG_SOFTWARE, compression="zlib", compressionargs=dict(level=1), predictor=True,
                         rowsperstrip=64, maxworkers=_threads)
    after = os.stat(photo)
    if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
        raise ValueError(tr("读取期间源文件变化"))
    os.replace(part, target)


def _write(raw, target, part, converter, scratch, shadows, encoding):
    if is_jpeg(raw):
        return _write_jpeg(raw, target, part)
    import rawpy
    from . import raw_frames
    from .working_image import _write_srgb_tiff

    before = os.stat(raw)
    engine = "libraw"
    try:
        pixels, lens, other, rotated = _decode(raw, shadows)
    except rawpy.LibRawFileUnsupportedError:
        if not converter:
            raise
        engine = "adobe-dng+libraw"
        try:
            pixels, lens, other, rotated = _decode_converted(converter, raw, scratch, shadows)
        except ValueError:  # parallel conversions occasionally end without a DNG and exit code 0
            pixels, lens, other, rotated = _decode_converted(converter, raw, scratch, shadows)
    if encoding == JPEG:
        import cv2

        pixels = cv2.convertScaleAbs(pixels, alpha=1 / 257)  # rounds, as (v + 128) // 257; no temporaries
        options = dict(compression="jpeg", compressionargs=dict(level=_JPEG_QUALITY, outcolorspace="rgb"))
    else:
        options = dict(compression="zlib", compressionargs=dict(level=1), predictor=True)
    source = _metadata(raw)
    height, width = pixels.shape[:2]
    names = [(code, "s", 0, _text(source[0].get(code)).encode("utf-8"), False) for code in (271, 272)]
    record = dict(raw_size=before.st_size, raw_mtime_ns=before.st_mtime_ns, engine=engine,
                  pixels=hashlib.sha1(pixels.data).hexdigest())  # what a later rebuild is checked against
    with open(part, "w+b") as stream:
        _write_srgb_tiff(stream, pixels, _srgb_profile(), [row for row in names if row[3]],
                         _exif(source, lens, other, (width, height), rotated), record,
                         software=SHADOW_SOFTWARE if shadows else SOFTWARE,
                         rowsperstrip=64, maxworkers=_threads, **options)
    after = os.stat(raw)
    if (after.st_size, after.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
        raise ValueError(tr("读取期间源文件变化"))
    raw_frames.keep_identity(part, target)  # a rebuild of an emptied file keeps what projects recorded
    os.replace(part, target)


def _job(raw, target, part, converter, scratch, shadows=False, encoding=TIFF16):
    """In a worker: None when the TIFF is published, else the reason as text (a raise would end the batch)."""
    import rawpy

    try:
        _write(raw, target, part, converter, scratch, shadows, encoding)
        return None
    except rawpy.LibRawError:
        return _no_converter(Path(raw).suffix.lower() == ".nef" and _high_efficiency(raw))
    except ValueError as error:
        return str(error)
    except MemoryError:
        return tr("内存不足，无法显影此文件。")
    except OSError as error:
        return tr("无法写入显影结果：{v0}", v0=error)
    except Exception:
        logging.getLogger(__name__).exception("raw development failed")
        return _no_converter(False)
    finally:
        with suppress(OSError):
            os.remove(part)


def _init(parent, threads):
    from .parallel_stars import _watch

    global _threads
    _threads = threads
    os.environ["OMP_NUM_THREADS"] = str(threads)  # LibRaw's OpenMP reads it when rawpy is first imported
    threading.Thread(target=_watch, args=(parent,), daemon=True).start()


def develop(raws, folder, progress=None, cancelled=None, shadows=None, encoding=TIFF16):
    """Develop outside this process, reusing current results. progress(done, total, message).

    Returns [dict(raw=str, path=str) or dict(raw=str, error=str)] in input order; unfinished rows are left out
    after cancellation. Each TIFF appears complete or not at all. Ask for JPEG only for meteor frames; the
    returned path may still be a current TIFF16 (see current_path).
    """
    from . import worker_pool
    from .performance import workers

    shadows = _shadows(shadows)  # read once: the whole batch is developed one way
    raws = [str(raw) for raw in raws]
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    targets, failed, pending, pixels, converting = {}, {}, {}, 0, False
    for raw in raws:
        if cancelled and cancelled():
            break
        have = current_path(raw, folder, encoding, shadows)
        target = targets[raw] = str(have or developed_path(raw, folder, shadows, encoding))
        if have or target in pending:
            continue
        try:
            info = raw_info(raw)
        except ValueError as error:
            failed[raw] = str(error)
            continue
        pending[target] = raw
        pixels = max(pixels, info["width"] * info["height"])
        converting = converting or "dng_bytes" in info
    outcomes = {}
    settled = len(targets) - sum(raw not in failed and targets[raw] in pending for raw in targets)

    def report(count=0):
        if progress:
            done = min(len(raws), settled + len(outcomes) + count)
            progress(done, len(raws), tr("正在转换照片 {v0}/{v1}", v0=done, v1=len(raws)))

    def check():
        if cancelled and cancelled():
            raise InterruptedError

    report()
    if pending:
        processes = workers(pixels * _BYTES_PER_PIXEL, limit=len(pending))
        if converting:
            processes = min(processes, _CONVERSIONS)
        threads = max(1, min(8, (os.cpu_count() or 1) // processes))
        converter = _converter()
        converter = converter and str(converter)
        scratch = tempfile.mkdtemp(prefix=".dng-", dir=folder)
        parts = {target: f"{target}.{os.getpid()}.part" for target in pending}

        def run(keys, count):
            jobs = [(key, _job, (pending[key], key, parts[key], converter, scratch, shadows, encoding)) for key in keys]
            return worker_pool.run(jobs, count, _init, (os.getpid(), threads), check, report,
                                   suspect=lambda value: value is not None)

        try:
            check()
            try:
                outcomes.update(run(list(pending), processes))
            except (worker_pool.PoolFailed, worker_pool.WorkersCrashed) as error:
                # One file that crashes its worker must not take the others: finish them one by one.
                logging.getLogger(__name__).warning("raw development pool failed: %s", error)
                for target, raw in pending.items():
                    check()
                    if made_from(target, raw, shadows):
                        continue
                    try:
                        outcomes.update(run([target], 1))
                    except (worker_pool.PoolFailed, worker_pool.WorkersCrashed) as error:
                        logging.getLogger(__name__).warning("raw development failed: %s", error)
                        outcomes[target] = tr("显影进程异常退出，未能显影此文件。")
                    report()
        except InterruptedError:
            pass
        finally:
            for part in parts.values():
                with suppress(OSError):
                    os.remove(part)
            shutil.rmtree(scratch, ignore_errors=True)
    rows = []
    for raw in raws:
        target = targets.get(raw)
        error = failed.get(raw) or outcomes.get(target)
        if error:
            rows.append(dict(raw=raw, error=error))
        elif target and (target in outcomes or made_from(target, raw, shadows)):
            rows.append(dict(raw=raw, path=target))
    return rows
