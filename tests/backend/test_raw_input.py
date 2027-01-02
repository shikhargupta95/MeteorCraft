"""Raw development on tiny generated DNGs. Set METEOR_RAW_SAMPLES to a folder of camera raws to run them too."""
import os
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import rawpy
import tifffile
from PIL import Image

from meteor_align import raw_frames, raw_input, worker_pool
from meteor_align.camera_lens import camera_key, camera_match
from meteor_align.desktop_stitch import _input_details
from meteor_align.duplicate_meteors import same_meteors
from meteor_align.image_input import validate_page
from meteor_align.stitch_meteor import is_base_frame

SAMPLES = os.environ.get("METEOR_RAW_SAMPLES", "")


def tiny_dng(path, orientation=1, make="Maker", value=4000):
    """A 64 x 48 Bayer DNG with a 56 x 40 default crop; LibRaw opens it like a camera file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    mosaic = np.full((48, 64), value, np.uint16)
    mosaic[:, :32] += 1000
    ascii_tags = [(code, "s", 0, text, True) for code, text in (
        (271, make), (272, "Body"), (36867, "2001:02:03 04:05:06"), (42036, "20mm lens"), (50708, "Body"),
        (50735, "123"))]
    matrix = (1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1)
    tifffile.imwrite(path, mosaic, photometric=32803, metadata=None, software=False, extratags=[
        *ascii_tags, (274, "H", 1, orientation, True), (33421, "H", 2, (2, 2), True),
        (33422, "B", 4, b"\0\1\1\2", True), (37386, "2I", 1, (20, 1), True), (41989, "H", 1, 20, True),
        (50706, "B", 4, b"\1\4\0\0", True), (50717, "I", 1, 16383, True), (50719, "I", 2, (4, 4), True),
        (50720, "I", 2, (56, 40), True), (50721, "2i", 9, matrix, True), (50728, "2I", 3, (1, 1) * 3, True)])
    return path


def night_dng(path, noise):
    """A dim 528 x 528 Bayer field over black level 1000 with unequal white balance and one bright square."""
    mosaic = np.empty((528, 528))
    for y, x, level in ((0, 0, 30), (0, 1, 40), (1, 0, 40), (1, 1, 20)):  # R, G, G, B above black
        mosaic[y::2, x::2] = 1000 + level
    mosaic += np.random.default_rng(1).normal(0, noise, mosaic.shape)
    mosaic[250:262, 250:262] = 12000
    matrix = (1, 1, 0, 1, 0, 1, 0, 1, 1, 1, 0, 1, 0, 1, 0, 1, 1, 1)
    tifffile.imwrite(path, np.rint(mosaic).astype(np.uint16), photometric=32803, metadata=None, extratags=[
        (33421, "H", 2, (2, 2), True), (33422, "B", 4, b"\0\1\1\2", True), (50706, "B", 4, b"\1\4\0\0", True),
        (50714, "H", 1, 1000, True), (50717, "I", 1, 16383, True), (50721, "2i", 9, matrix, True),
        (50728, "2I", 3, (1, 2, 1, 1, 5, 8), True)])
    return path


class RawInputTest(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.out = self.root / "显影"
        patcher = patch.object(raw_input, "_converter", return_value=None)
        self.converter = patcher.start()
        self.addCleanup(patcher.stop)

    def names(self):
        return sorted(path.name for path in self.out.iterdir())

    def test_develop_publishes_upright_tiffs_the_app_reads_and_reuses_them(self):
        first = tiny_dng(self.root / "a" / "frame.dng")
        second = tiny_dng(self.root / "b" / "frame.dng", orientation=6)
        broken = self.root / "broken.nef"
        broken.write_bytes(b"not a raw")
        short = self.root / "short.dng"
        short.write_bytes(first.read_bytes()[:-500])
        with self.assertRaisesRegex(ValueError, "Adobe DNG Converter"):
            raw_input.raw_info(broken)
        with patch.object(raw_input, "_converter", return_value="converter.exe"):
            with self.assertRaises(ValueError) as refused:
                raw_input.raw_info(broken)
        self.assertNotIn("Adobe", str(refused.exception))  # it is installed already
        seen = []
        rows = raw_input.develop([first, broken, second, short], self.out,
                                 progress=lambda *row: seen.append(row[:2]))
        self.assertEqual([row["raw"] for row in rows], [str(first), str(broken), str(second), str(short)])
        self.assertEqual(["error" in row for row in rows], [False, True, False, True])
        self.assertEqual(seen[-1], (4, 4))
        paths = [Path(rows[i]["path"]) for i in (0, 2)]
        self.assertEqual(paths, [raw_input.developed_path(path, self.out) for path in (first, second)])
        self.assertEqual(self.names(), sorted(path.name for path in paths))  # no partial or temporary files
        for path, raw, size in zip(paths, (first, second), ((56, 40), (40, 56))):
            info = raw_input.raw_info(raw)
            self.assertEqual((info["width"], info["height"]), size)
            with tifffile.TiffFile(path) as image:
                self.assertEqual(validate_page(image.pages[0])[1::-1], size)
                self.assertEqual(image.pages[0].dtype, np.uint16)
            self.assertLess(path.stat().st_size, raw_input.estimated_bytes(info))
            with Image.open(path) as image:
                top = image.getexif()
                exif = top.get_ifd(34665)
                self.assertEqual((image.size, top[271], top[272]), (size, "Maker", "Body"))
                self.assertEqual([exif[code] for code in (42033, 42036, 37386, 41989, 36867)],
                                 ["123", "20mm lens", 20.0, 20, "2001:02:03 04:05:06"])
                self.assertEqual((exif[40962], exif[40963]), size)
            self.assertEqual(camera_key(path), ["Maker", "Body", "123", "20mm lens", 20.0, "raw", *size])
            self.assertTrue(raw_input.is_developed(path) and raw_input.is_current(raw, self.out))
        _input_details(paths)
        stamps = [path.stat().st_mtime_ns for path in paths]
        self.assertEqual(raw_input.develop([first, second], self.out), [rows[0], rows[2]])
        self.assertEqual([path.stat().st_mtime_ns for path in paths], stamps)
        tiny_dng(first, value=5000)
        os.utime(first, ns=(1, 1))
        self.assertFalse(raw_input.is_current(first, self.out))
        raw_input.develop([first], self.out)
        self.assertTrue(raw_input.is_current(first, self.out))

    def test_a_jpg_becomes_an_upright_8_bit_tiff_with_its_camera_facts(self):
        from meteor_align.final_export import original_file
        from meteorcraft_ui.ui.materials import prefer_tiff

        photo = self.root / "a" / "IMG_1.JPG"
        photo.parent.mkdir()
        exif = Image.Exif()
        exif[271], exif[272], exif[274] = "Maker", "Body", 6  # turned a quarter
        exif.get_ifd(34665).update({36867: "2001:02:03 04:05:06", 42036: "20mm lens", 37386: 20.0, 41989: 20})
        pixels = np.zeros((40, 56, 3), np.uint8)
        pixels[:, :28] = 200
        Image.fromarray(pixels).save(photo, exif=exif, quality=95)

        info = raw_input.raw_info(photo)
        self.assertEqual((info["width"], info["height"], info["bit_depth"]), (40, 56, 8))
        row = raw_input.develop([photo], self.out, shadows=True)[0]
        path = Path(row["path"])
        self.assertEqual(path, raw_input.developed_path(photo, self.out, False))
        with tifffile.TiffFile(path) as image:
            validate_page(image.pages[0])
            made = image.asarray()
        self.assertEqual((made.shape, made.dtype), ((56, 40, 3), np.uint8))
        self.assertGreater(made[:20].mean(), 150)  # the bright left half is now on top
        self.assertLess(made[-20:].mean(), 50)
        np.testing.assert_array_equal(_input_details([path])[0], [(40, 56)])
        self.assertTrue(camera_match(path, camera_key(path)))
        self.assertTrue(raw_input.is_current(photo, self.out))
        self.assertTrue(raw_input.is_converted(path))
        self.assertFalse(raw_input.is_developed(path))  # never treated as uncorrected, emptied or rebuilt
        self.assertEqual(original_file(dict(path=str(path), original_path=str(photo))), str(path))

        broken = self.root / "a" / "broken.jpg"
        broken.write_bytes(photo.read_bytes()[:200])
        self.assertIn("JPG", raw_input.develop([broken], self.out)[0]["error"])

        names = [self.root / name for name in ("x.nef", "x.jpg", "y.tif", "y.jpeg", "z.jpg")]
        self.assertEqual(prefer_tiff(names)[0], [names[0], names[2], names[4]])

    def test_clipped_shadow_noise_does_not_tint_dark_areas_or_touch_bright_ones(self):
        clean, noisy = (raw_input._decode(night_dng(self.root / f"{noise}.dng", noise), True)[0] for noise in (0, 60))

        def linear(pixels):
            code = pixels / 65535
            return np.where(code <= 0.04045, code / 12.92, ((code + 0.055) / 1.055) ** 2.4) * 65535

        expected = linear(clean[16:200, 16:200]).mean((0, 1))
        around = np.ones((64, 64), bool)
        around[18:46, 18:46] = False  # the square and its demosaic fringe
        for found in (linear(noisy[16:200, 16:200]), linear(noisy[224:288, 224:288][around])):
            np.testing.assert_allclose(found.reshape(-1, 3).mean(0), expected, rtol=0.15)
        np.testing.assert_array_equal(noisy[253:259, 253:259], clean[253:259, 253:259])

    def test_shadow_setting_makes_its_own_file_and_rebuilds_the_same_way(self):
        raw = tiny_dng(self.root / "a.dng")
        plain = raw_input.develop([raw], self.out, shadows=False)[0]["path"]
        fixed = raw_input.develop([raw], self.out, shadows=True)[0]["path"]
        self.assertNotEqual(plain, fixed)
        self.assertTrue(raw_input.is_current(raw, self.out, False) and raw_input.is_current(raw, self.out, True))
        self.assertGreater(raw_frames.hollow(fixed), -1)
        self.assertEqual(raw_frames.restore({fixed: raw}), [dict(path=fixed)])

    def test_cancel_keeps_only_finished_photos(self):
        raws = [tiny_dng(self.root / f"{index}.dng") for index in range(3)]
        self.assertEqual(raw_input.develop(raws, self.out, cancelled=lambda: True), [])
        self.assertEqual(self.names(), [])
        rows = raw_input.develop(raws, self.out, cancelled=lambda: any(self.out.glob("*.tif")))
        for row in rows:
            tifffile.imread(row["path"])
        self.assertTrue(all(name.endswith(".tif") for name in self.names()), self.names())

    def test_a_crashing_pool_is_retried_one_file_at_a_time(self):
        raws = [tiny_dng(self.root / f"{index}.dng") for index in range(3)]
        real = worker_pool.run

        def crash(jobs, *args, **kwargs):
            if len(jobs) > 1 or jobs[0][2][0] == str(raws[1]):
                raise worker_pool.WorkersCrashed("crashed")
            return real(jobs, *args, **kwargs)

        with patch.object(worker_pool, "run", crash):
            rows = raw_input.develop(raws, self.out)
        self.assertEqual(["error" in row for row in rows], [False, True, False])

    def test_high_efficiency_nef_needs_the_converter(self):
        raw = tiny_dng(self.root / "frame.nef")
        with patch.object(raw_input, "_metadata", return_value=({}, {}, {0x51: bytes(10) + b"\x0e\0"})):
            with self.assertRaisesRegex(ValueError, "Adobe DNG Converter"):
                raw_input.raw_info(raw)
            plain = raw_input.estimated_bytes(dict(width=56, height=40))
            self.converter.return_value = "converter.exe"
            self.assertGreater(raw_input.estimated_bytes(raw_input.raw_info(raw)), plain)
        with patch.object(raw_input, "_metadata", return_value=({}, {}, {0x93: 3})):
            self.assertNotIn("dng_bytes", raw_input.raw_info(raw))

    def test_an_undecodable_raw_is_developed_through_a_temporary_dng(self):
        raw = tiny_dng(self.root / "frame.nef")
        self.out.mkdir()
        target = raw_input.developed_path(raw, self.out)
        real, commands = raw_input._decode, []

        def decode(path, shadows=False):
            if Path(path).suffix == ".nef":
                raise rawpy.LibRawFileUnsupportedError()
            return real(path)

        def convert(command, **options):
            commands.append(command)
            self.assertTrue(options["timeout"])
            shutil.copy(command[-1], Path(command[-2]) / "frame.dng")

        with patch.object(raw_input, "_decode", decode), patch.object(raw_input.subprocess, "run", convert):
            job = (str(raw), str(target), str(target) + ".part")
            self.assertIn("Adobe DNG Converter", raw_input._job(*job, None, str(self.out)))
            self.assertIsNone(raw_input._job(*job, "converter.exe", str(self.out)))
        self.assertEqual(commands[0][:4], ["converter.exe", "-c", "-p0", "-d"])
        self.assertEqual(self.names(), [target.name])  # the DNG and its folder are gone
        with tifffile.TiffFile(target) as image:
            self.assertIn("adobe-dng+libraw", image.pages[0].description)
        self.assertTrue(raw_input.is_current(raw, self.out))  # the converter is not installed any more

        attempts = []

        def fails_once(command, **options):
            attempts.append(command)
            if len(attempts) > 1:
                shutil.copy(command[-1], Path(command[-2]) / "frame.dng")

        with patch.object(raw_input, "_decode", decode), patch.object(raw_input.subprocess, "run", fails_once):
            target.unlink()
            self.assertIsNone(raw_input._job(*job, "converter.exe", str(self.out)))
        self.assertEqual((len(attempts), self.names()), (2, [target.name]))

        def produces_nothing(command, **options):
            pass

        with patch.object(raw_input, "_decode", decode), patch.object(raw_input.subprocess, "run", produces_nothing):
            target.unlink()
            self.assertIn("Adobe DNG Converter", raw_input._job(*job, "converter.exe", str(self.out)))
        self.assertEqual(self.names(), [])

    def test_jpeg_meteor_frames_live_beside_the_tiff16(self):
        raw = tiny_dng(self.root / "frame.dng")
        rows = raw_input.develop([raw], self.out, encoding=raw_input.JPEG)
        jpeg = raw_input.developed_path(raw, self.out, encoding=raw_input.JPEG)
        self.assertEqual(rows, [dict(raw=str(raw), path=str(jpeg))])
        self.assertTrue(raw_input.is_current(raw, self.out, encoding=raw_input.JPEG))
        self.assertFalse(raw_input.is_current(raw, self.out))  # a base photo cannot be JPEG
        stamp = jpeg.stat().st_mtime_ns
        master = Path(raw_input.develop([raw], self.out)[0]["path"])
        self.assertEqual(master, raw_input.developed_path(raw, self.out))
        self.assertEqual(self.names(), sorted((jpeg.name, master.name)))
        self.assertEqual(jpeg.stat().st_mtime_ns, stamp)
        with tifffile.TiffFile(jpeg) as small, tifffile.TiffFile(master) as full:
            page = small.pages[0]
            self.assertEqual((int(page.compression), int(page.photometric), page.rowsperstrip, page.dtype),
                             (7, 2, 40, np.uint8))
            small.filehandle.seek(page.dataoffsets[0])
            data = small.filehandle.read(page.databytecounts[0])
            start = data.find(b"\xff\xc0")
            self.assertEqual([data[start + 11 + 3 * channel] for channel in range(3)], [0x11] * 3)  # 4:4:4
            expected = ((full.pages[0].asarray().astype(np.uint32) + 128) // 257).astype(int)
            self.assertLess(np.abs(page.asarray().astype(int) - expected).mean(axis=(0, 1)).max(), 1)  # colours survive
            for code in (305, 34675):
                self.assertEqual(page.tags[code].value, full.pages[0].tags[code].value)
        with tifffile.TiffFile(jpeg) as image:
            self.assertEqual(validate_page(image.pages[0])[1::-1], (56, 40))
        self.assertEqual(camera_key(jpeg), camera_key(master))
        self.assertLess(jpeg.stat().st_size, raw_input.estimated_bytes(raw_input.raw_info(raw), raw_input.JPEG))
        # A meteor request now has its own file, and falls back to the TIFF16 when that is gone.
        self.assertEqual(raw_input.current_path(raw, self.out, encoding=raw_input.JPEG), jpeg)
        jpeg.unlink()
        self.assertEqual(raw_input.develop([raw], self.out, encoding=raw_input.JPEG)[0]["path"], str(master))
        self.assertEqual(self.names(), [master.name])

    def test_the_jpeg_frame_and_tiff16_base_of_one_raw_are_the_same_photo(self):
        first = tiny_dng(self.root / "first.dng")
        other = tiny_dng(self.root / "other.dng", value=5000)
        os.utime(first, ns=(10**18, 10**18))
        os.utime(other, ns=(10**18 + 10**10, 10**18 + 10**10))
        small = [row["path"] for row in raw_input.develop([first, other], self.out, encoding=raw_input.JPEG)]
        record = dict(image=raw_input.develop([first], self.out)[0]["path"])
        self.assertTrue(is_base_frame(dict(path=small[0]), record))
        self.assertTrue(is_base_frame(dict(path=str(self.root / "gone.tif"), original_path=small[0]), record))
        self.assertFalse(is_base_frame(dict(path=small[1]), record))
        plain = self.root / "plain.tif"
        tifffile.imwrite(plain, np.zeros((40, 56, 3), np.uint16), photometric="rgb")
        self.assertFalse(is_base_frame(dict(path=str(plain)), record))
        self.assertFalse(is_base_frame(dict(path=small[0]), dict(image=str(plain))))

    def test_a_developed_raw_never_shares_a_lens_with_another_tiff_of_its_camera(self):
        raw = tiny_dng(self.root / "frame.dng")
        developed = Path(raw_input.develop([raw], self.out)[0]["path"])
        export = self.root / "export.tif"
        with Image.open(developed) as image:
            exif = image.getexif()
            exif.get_ifd(0x8769)
            del exif[305]
        Image.new("RGB", (56, 40)).save(export, exif=exif)
        self.assertNotEqual(camera_key(developed), camera_key(export))
        self.assertIs(camera_match(export, camera_key(developed)), False)
        self.assertIs(camera_match(developed, camera_key(export)), False)
        self.assertIs(camera_match(developed, camera_key(developed)), True)
        bare = self.root / "bare.tif"
        Image.new("RGB", (56, 40)).save(bare)
        self.assertIsNone(camera_match(bare, camera_key(developed)))  # no EXIF: the stars decide
        # and one body is still one camera for the duplicate report
        trail = {"target": [[0, 0], [100, 0], [100, 4], [0, 4]]}
        items = [("one", str(developed), trail), ("two", str(export), trail)]
        self.assertEqual(same_meteors(items, 6000, time_of=lambda path: None), {})

    @unittest.skipUnless(os.path.isdir(SAMPLES), "METEOR_RAW_SAMPLES is not set")
    def test_camera_samples(self):
        self.converter.return_value = os.environ.get("METEOR_DNG_CONVERTER")  # for Nikon High Efficiency
        raws = [sorted(folder.iterdir())[0] for folder in sorted(Path(SAMPLES).iterdir()) if folder.is_dir()]
        rows = raw_input.develop(raws, self.out)
        self.assertEqual([row for row in rows if "error" in row], [])
        for raw, row in zip(raws, rows):
            info = raw_input.raw_info(raw)
            with tifffile.TiffFile(row["path"]) as image:
                self.assertEqual(validate_page(image.pages[0])[1::-1], (info["width"], info["height"]))
            self.assertIsNotNone(camera_key(row["path"]), raw.name)


if __name__ == "__main__":
    unittest.main()
