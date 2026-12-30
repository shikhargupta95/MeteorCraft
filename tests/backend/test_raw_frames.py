"""Emptying and rebuilding developed raws, on tiny generated DNGs."""
import inspect
import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import tifffile
from PIL.TiffImagePlugin import ImageFileDirectory_v2

from meteor_align import raw_frames, raw_input, raw_workspace
from meteor_align.detail_cache import read_pixels
from meteor_align.project import signature
from meteor_align.working_image import _write_srgb_tiff
from tests.backend.test_raw_input import tiny_dng

# Dies inside the punch, after the first strip and before the rest.
_KILLED = """
import ctypes, os, sys
from meteor_align import raw_frames
punch = raw_frames._punch
def ranges(first, *rest):
    yield first
    os._exit(7)
raw_frames._punch = lambda stream, rows: punch(stream, ranges(*rows))
raw_frames.hollow(sys.argv[1])
"""


@unittest.skipUnless(os.name == "nt", "sparse files are released through Windows")
class RawFramesTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.out = self.root / "显影"
        patcher = patch.object(raw_input, "_converter", return_value=None)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.raw = tiny_dng(self.root / "frame.dng")
        self.path = Path(raw_input.develop([self.raw], self.out)[0]["path"])
        os.utime(self.path, ns=(10**18, 10**18))  # any later write would show
        self.full = self.path.read_bytes()
        self.signature = signature(self.path)

    def hollow(self):
        raw_frames.hollow(self.path)
        self.assertTrue(raw_frames.is_hollow(self.path))

    def names(self):
        return sorted(path.name for path in self.out.iterdir())

    def test_hollow_keeps_identity_and_header_and_restore_returns_the_same_bytes(self):
        self.assertFalse(raw_frames.is_hollow(self.path))
        inode = self.path.stat().st_ino
        self.hollow()
        self.assertEqual(signature(self.path), self.signature)
        self.assertEqual(self.path.stat().st_ino, inode)
        start = raw_frames._header(self.path)["offsets"][0]
        self.assertEqual(self.path.read_bytes()[:start], self.full[:start])
        self.assertTrue(raw_input.is_developed(self.path))
        self.assertFalse(raw_input.is_current(self.raw, self.out))
        with self.assertRaises(Exception):  # a reader that was not given a restored file fails loudly
            read_pixels(self.path)
        self.assertEqual(raw_frames.hollow(self.path), 0)
        self.assertEqual(raw_frames.restore({self.path: self.raw}), [dict(path=str(self.path))])
        self.assertEqual((self.path.read_bytes(), signature(self.path)), (self.full, self.signature))
        self.assertEqual(self.names(), [self.path.name])
        self.assertEqual(raw_frames.restore({self.path: self.raw}), [])  # full files are left alone

    def test_an_emptied_file_is_never_current_in_either_encoding(self):
        # Without this check an import reports the raw as developed and hands out a photo with no pixels.
        for encoding in ("tiff16", "jpeg"):
            with self.subTest(encoding):
                options = {} if encoding == "tiff16" else dict(encoding=encoding)
                if options and "encoding" not in inspect.signature(raw_input.develop).parameters:
                    self.skipTest("develop() has no encoding argument yet")
                folder = self.root / encoding
                path = raw_input.develop([self.raw], folder, **options)[0]["path"]
                self.assertTrue(raw_input.is_current(self.raw, folder, **options))
                full = Path(path).read_bytes()
                raw_frames.hollow(path)
                self.assertFalse(raw_input.is_current(self.raw, folder, **options))
                self.assertEqual(raw_frames.restore({path: self.raw}), [dict(path=path)])
                self.assertEqual(Path(path).read_bytes(), full)

    def test_importing_the_raw_again_fills_the_file_with_its_old_time(self):
        self.hollow()
        self.assertEqual(raw_input.develop([self.raw], self.out), [dict(raw=str(self.raw), path=str(self.path))])
        self.assertEqual((self.path.read_bytes(), signature(self.path)), (self.full, self.signature))

    def test_a_process_killed_while_emptying_leaves_the_old_time(self):
        root = Path(__file__).resolve().parents[2]
        done = subprocess.run([sys.executable, "-c", _KILLED, str(self.path)], cwd=root, timeout=120)
        self.assertEqual(done.returncode, 7)
        self.assertEqual(signature(self.path), self.signature)
        self.assertTrue(raw_frames.is_hollow(self.path))

    def test_a_changed_or_missing_raw_publishes_nothing(self):
        self.hollow()
        emptied = self.path.read_bytes()
        os.utime(self.raw, ns=(1, 1))
        for _ in range(2):
            (row,) = raw_frames.restore({self.path: self.raw})
            self.assertIn(str(self.raw), row["error"])
            self.assertEqual((self.path.read_bytes(), signature(self.path)), (emptied, self.signature))
            self.raw.unlink(missing_ok=True)

    def test_import_of_a_changed_raw_does_not_inherit_the_old_time(self):
        self.hollow()
        tiny_dng(self.raw, value=5000)
        raw_input.develop([self.raw], self.out)
        self.assertNotEqual(self.path.stat().st_mtime_ns, self.signature[2])

    def rewrite_header(self, **changes):
        """Stand for a hollow file written by a build whose decode gave something else."""
        with tifffile.TiffFile(self.path, mode="r+") as image:
            tag = image.pages[0].tags[270]
            record = dict(json.loads(tag.value), **changes)
            tag.overwrite(json.dumps(record))
        os.utime(self.path, ns=(10**18, 10**18))

    def test_different_pixels_are_handed_back_instead_of_published(self):
        self.hollow()
        self.rewrite_header(pixels="0" * 40)
        emptied = self.path.read_bytes()
        (row,) = raw_frames.restore({self.path: self.raw})
        self.assertEqual(self.path.read_bytes(), emptied)
        self.assertEqual(self.names(), sorted([self.path.name, self.path.name + ".rebuilt"]))
        raw_frames.publish_changed(row)
        self.assertFalse(raw_frames.is_hollow(self.path))
        self.assertNotEqual(self.path.stat().st_mtime_ns, self.signature[2])
        self.assertEqual(self.names(), [self.path.name])

    def test_a_file_filled_meanwhile_is_left_alone(self):
        self.hollow()
        develop = raw_input.develop

        def filled(*args, **kwargs):
            rows = develop(*args, **kwargs)
            self.path.write_bytes(self.full)  # someone else restored it first
            os.utime(self.path, ns=(10**18, 10**18))
            return rows

        with patch.object(raw_input, "develop", filled):
            self.assertEqual(raw_frames.restore({self.path: self.raw}), [dict(path=str(self.path))])
        self.assertEqual((self.path.read_bytes(), signature(self.path)), (self.full, self.signature))
        self.assertEqual(self.names(), [self.path.name])

    def test_a_development_error_names_the_photo_and_publishes_nothing(self):
        self.hollow()
        emptied = self.path.read_bytes()
        failed = [dict(raw=str(self.raw), error="no converter")]
        with patch.object(raw_input, "develop", return_value=failed):
            (row,) = raw_frames.restore({self.path: self.raw})
        self.assertIn(self.path.name, row["error"])
        self.assertIn("no converter", row["error"])
        self.assertEqual(self.path.read_bytes(), emptied)

    def test_a_larger_rebuild_is_not_published_and_a_smaller_one_is_padded(self):
        self.hollow()
        os.truncate(self.path, len(self.full) - 4)
        os.utime(self.path, ns=(10**18, 10**18))
        (row,) = raw_frames.restore({self.path: self.raw})
        self.assertIn("changed", row)
        raw_frames.discard_changed(row)
        self.assertEqual(self.names(), [self.path.name])
        os.truncate(self.path, len(self.full) + 100)
        os.utime(self.path, ns=(10**18, 10**18))
        kept = signature(self.path)
        self.assertEqual(raw_frames.restore({self.path: self.raw}), [dict(path=str(self.path))])
        self.assertEqual(signature(self.path), kept)
        self.assertEqual(self.path.read_bytes(), self.full + bytes(100))

    def test_only_a_file_that_can_be_rebuilt_is_offered_for_emptying(self):
        self.assertGreater(raw_frames.releasable(self.path, self.raw), 0)
        with patch.object(raw_input, "SOFTWARE", raw_input.SOFTWARE_PREFIX + " 9"):  # a newer recipe
            self.assertEqual(raw_frames.releasable(self.path, self.raw), 0)
        self.rewrite_header(engine="adobe-dng+libraw")  # and no converter here
        self.assertEqual(raw_frames.releasable(self.path, self.raw), 0)
        self.rewrite_header(engine="libraw")
        os.utime(self.raw, ns=(1, 1))
        self.assertEqual(raw_frames.releasable(self.path, self.raw), 0)
        self.raw.unlink()
        self.assertEqual(raw_frames.releasable(self.path, self.raw), 0)
        self.hollow()
        self.assertEqual(raw_frames.releasable(self.path, self.raw), 0)

    def test_a_drive_without_sparse_files_keeps_the_photo(self):
        with patch.object(raw_frames, "_SPARSE", 0), self.assertRaises(OSError):
            raw_frames.hollow(self.path)
        self.assertEqual((self.path.read_bytes(), signature(self.path)), (self.full, self.signature))

    def test_only_developed_files_with_a_pixel_hash_can_be_emptied(self):
        other = self.root / "black.tif"
        tifffile.imwrite(other, np.zeros((4, 4, 3), np.uint16), photometric="rgb")
        self.assertFalse(raw_frames.is_hollow(other))
        with self.assertRaises(ValueError):
            raw_frames.hollow(other)
        self.rewrite_header(pixels="")
        with self.assertRaises(ValueError):
            raw_frames.hollow(self.path)

    def test_a_jpeg_compressed_developed_file_is_emptied_the_same_way(self):
        target = self.root / "jpeg.tif"
        pixels = np.random.default_rng(1).integers(0, 255, (600, 800, 3), np.uint8)
        with open(target, "w+b") as stream:
            _write_srgb_tiff(stream, pixels, b"", [], ImageFileDirectory_v2(), dict(pixels="x"),
                             software=raw_input.SOFTWARE, compression="jpeg", rowsperstrip=64,
                             compressionargs=dict(level=95, outcolorspace="rgb"))
        before, used = signature(target), raw_workspace.used_bytes(self.root)
        self.assertGreater(raw_frames.hollow(target), 300_000)
        self.assertLess(raw_workspace.used_bytes(self.root), used - 300_000)  # what Settings shows
        self.assertTrue(raw_frames.is_hollow(target))
        self.assertEqual(signature(target), before)


if __name__ == "__main__":
    unittest.main()
