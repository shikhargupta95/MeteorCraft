import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import imagecodecs
import numpy as np
import tifffile
from PIL import Image, ImageCms

from meteor_align.local_framing import FramedCanvas
from meteor_align.panorama import StereoCanvas
from meteor_align.panorama_encoding import encode_panorama, needs_bigtiff
from meteor_align.panorama_output import normalize, output_canvas, recommended_size
from meteor_align.scaled_canvas import ScaledCanvas
from meteor_align.export_checkpoint import TileCheckpoint
from meteor_align.desktop_stitch import export_requirements
from meteor_align.panorama_target import canvas_from_payload
from unittest.mock import Mock, patch


class PanoramaOutputTests(unittest.TestCase):
    def test_gpu_failure_replays_current_block_and_keeps_following_blocks_on_cpu(self):
        from meteor_align import gpu_export_color as gpu

        device = Mock()
        device.run.side_effect = [b"gpu result", RuntimeError("device lost")]
        cpu = Mock(return_value=b"cpu result")
        with patch.object(gpu, "_device", device), patch.object(gpu, "_unavailable", False), \
                patch.object(gpu.hashlib, "sha256") as digest:
            digest.return_value.hexdigest.return_value = gpu._SOURCE_HASH
            converter = gpu.select_converter(20_000_000, b"source", b"target", cpu)
            self.assertEqual(converter(1, b"source", b"target"), b"gpu result")
            with self.assertLogs(gpu.__name__, level="WARNING"):
                self.assertEqual(converter(2, b"source", b"target"), b"cpu result")
            self.assertEqual(converter(3, b"source", b"target"), b"cpu result")
            self.assertEqual([call.args[0] for call in cpu.call_args_list], [2, 3])
            self.assertEqual(device.run.call_count, 2)
            device.close.assert_called_once()

    def test_native_export_distinguishes_container_size_from_renderer_pixel_limit(self):
        composition = (b'p w1600 h1600 f4 v270\ni w6000 h4000\ni w6000 h4000\n'
                       b'# meteorcraft-render {"bounds":[[10,10],[1580,1580]],'
                       b'"layers":[[800,900],[850,910]],"wrap":false}\n')
        work, output = export_requirements(composition, (58586, 58586), {"percent": 50})
        self.assertGreater(work, 2**32)
        self.assertGreater(output, 2**32)
        full_work, full_output = export_requirements(composition, (58586, 58586), {"percent": 100})
        self.assertGreater(full_work, work)
        self.assertGreater(full_output, output)
        periodic = composition.replace(b'"wrap":false', b'"wrap":true')
        with self.assertRaisesRegex(ValueError, "像素上限"):
            export_requirements(periodic, (58586, 58586), {"percent": 100})

    def test_large_canvas_roundtrip_and_tiff_container(self):
        base = FramedCanvas(StereoCanvas([20, 70], [-1, -1], .002, [1001, 1001]), {})
        original = ScaledCanvas(base, [6000, 6000])
        original.recommended_size = [24498, 24498]
        full, half = (output_canvas(original, {"percent": percent}) for percent in (100, 50))
        self.assertTrue(needs_bigtiff(full.size, 16))
        self.assertFalse(needs_bigtiff(half.size, 16))
        points = np.array([[0, 0], [.5, .5], [.8, .1], [1, 1]])
        for canvas in (full, half):
            restored = canvas_from_payload(canvas.payload())
            np.testing.assert_allclose(restored.pixel_to_sky_points(points*(np.array(canvas.size)-1)),
                                       base.pixel_to_sky_points(points*(np.array(base.size)-1)))

    def test_tile_retry_verifies_saved_pixels(self):
        with TemporaryDirectory() as tmp:
            marker = Mock(array_folder=Path(tmp).resolve())
            marker.read.return_value = None
            tiles = ["left", "right"]
            writer = TileCheckpoint(marker, tiles)
            pixels = np.full((3, 4, 4), 12345, np.uint16)
            writer.save_tile(0, "left", pixels)
            marker.read.return_value = ({"checks": marker.write.call_args.args[1]}, {})
            resumed = TileCheckpoint(marker, tiles)
            np.testing.assert_array_equal(resumed.read_tile(0, "left"), pixels)
            self.assertIsNone(resumed.read_tile(1, "right"))
            (marker.array_folder / "tile-0.npy").write_bytes(b"incomplete")
            with self.assertRaisesRegex(ValueError, "损坏"):
                resumed.read_tile(0, "left")

    def test_scale_preserves_composition_and_uses_lens_sampling(self):
        framed = FramedCanvas(StereoCanvas([5, 70], [-1, -1], .002, [1001, 1001]), {})
        formal = ScaledCanvas(framed, [4000, 4000])
        formal.recommended_size = recommended_size(
            framed, {"sources": [{"id": "camera"}]}, {"intrinsics": [1000, 3000, 2000]}, formal.size, False)
        self.assertEqual(formal.recommended_size, [2001, 2001])
        self.assertIs(output_canvas(formal, None), formal)
        full = output_canvas(formal, {})
        for options, width in [({"percent": 50}, 1000), ({"width": 640}, 640)]:
            small = output_canvas(formal, options)
            self.assertEqual(small.size, [width, width])
            points = np.array([[0., 0.], [.5, .5], [.3, .8], [1., 1.]])
            np.testing.assert_allclose(full.pixel_to_sky_points(points*(full.size[0]-1)),
                                       small.pixel_to_sky_points(points*(width-1)), atol=1e-10)

    def test_share_and_master_encodings(self):
        icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        rgba = np.zeros((12, 18, 4), dtype=np.uint16)
        rgba[:, 9:] = [30000, 16000, 2000, 65535]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = root/"source.tif"
            tifffile.imwrite(source, rgba, photometric="rgb", extrasamples="unassalpha", iccprofile=icc)
            for fmt, bits in [("png", 8), ("jpeg", 8), ("tiff", 8), ("tiff", 16)]:
                target = root/f"image-{bits}.{fmt}"
                encode_panorama(source, target, normalize(dict(format=fmt, bits=bits, background="#FFFFFF")))
                if fmt == "tiff":
                    with tifffile.TiffFile(target) as image:
                        page = image.pages[0]
                        self.assertEqual(page.bitspersample, bits)
                        self.assertEqual(page.tags[34675].value, icc)
                        np.testing.assert_array_equal(page.asarray(), rgba if bits == 16 else
                                                      np.rint(rgba/257).astype(np.uint8))
                else:
                    with Image.open(target) as image:
                        self.assertEqual(image.info["icc_profile"], icc)
                        self.assertEqual(image.size, (18, 12))
                        if fmt == "png":
                            self.assertEqual(image.getpixel((0, 0))[3], 0)
                        else:
                            self.assertGreater(min(image.getpixel((1, 1))), 245)


    def test_cancelling_lzw_between_strips_discards_partial_output(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
            source, target = root / "input.tif", root / "output.tif"
            tifffile.imwrite(source, np.zeros((32, 64, 4), np.uint16), compression="deflate",
                             rowsperstrip=4, photometric="rgb", extrasamples="unassalpha", iccprofile=icc)
            cancelled = Mock(side_effect=[False, True])
            with self.assertRaises(InterruptedError):
                encode_panorama(source, target, {"format": "tiff"}, cancelled=cancelled)
            self.assertFalse(target.exists())

    def test_lzw_encodes_compressed_strips_and_tiled_color_outputs(self):
        icc = imagecodecs.cms_profile("adobergb")
        rgba = np.random.default_rng(42).integers(0, 65536, (23, 31, 4), dtype=np.uint16)
        rgba[0, 0] = [12000, 28000, 35000, 0]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, layout in (("strips", {"rowsperstrip": 7}), ("tiles", {"tile": (16, 16)})):
                source = root / f"{name}.tif"
                tifffile.imwrite(
                    source, rgba, photometric="rgb", extrasamples="unassalpha", iccprofile=icc,
                    compression="deflate", byteorder=">", resolution=(150, 150),
                    resolutionunit="INCH", **layout,
                )
                for color in ("source", "srgb"):
                    for bits in (8, 16):
                        with self.subTest(layout=name, color=color, bits=bits):
                            target = root / f"{name}-{color}-{bits}.tif"
                            # LittleCMS generates an Adobe RGB-compatible test profile.
                            with patch.object(ImageCms, "getProfileDescription",
                                              return_value="Adobe RGB (1998)"):
                                encode_panorama(source, target, {"bits": bits, "color": color})
                            with tifffile.TiffFile(target) as image:
                                page = image.pages[0]
                                self.assertFalse(image.is_bigtiff)
                                self.assertEqual(page.compression, tifffile.COMPRESSION.LZW)
                                self.assertEqual(page.extrasamples, (tifffile.EXTRASAMPLE.UNASSALPHA,))
                                self.assertEqual(page.bitspersample, bits)
                                self.assertEqual(page.resolution, (150, 150))
                                self.assertEqual(page.resolutionunit, tifffile.RESUNIT.INCH)
                                self.assertNotIn("Predictor", page.tags)
                                target_icc = page.tags[34675].value
                                expected = rgba.copy()
                                if color == "source":
                                    self.assertEqual(target_icc, icc)
                                else:
                                    self.assertNotEqual(target_icc, icc)
                                    expected[..., :3] = imagecodecs.cms_transform(
                                        np.ascontiguousarray(rgba[..., :3]), icc, target_icc,
                                        colorspace="RGB", outcolorspace="RGB", outdtype="uint16",
                                        intent=imagecodecs.CMS.INTENT.RELATIVE_COLORIMETRIC,
                                    )
                                if bits == 8:
                                    expected = np.rint(expected / 257).astype(np.uint8)
                                np.testing.assert_array_equal(page.asarray(), expected)


class ExportSettingsTests(unittest.TestCase):
    def test_each_invalid_setting_is_named(self):
        from meteor_align.panorama_output import filename, normalize
        for options, text in (([], "规格"), (dict(extra=1), "规格"), (dict(percent=30), "25%"),
                              (dict(width=1), "至少 2"), (dict(acceleration="gpu"), "仅 CPU"),
                              (dict(format="gif"), "色彩空间"), (dict(color="p3"), "色彩空间"),
                              (dict(format="png"), "8 位"), (dict(quality=0), "JPEG 质量"),
                              (dict(background="black"), "背景颜色")):
            with self.subTest(options=options), self.assertRaisesRegex(ValueError, text):
                normalize(options)
        self.assertEqual(normalize(dict(background="#abcdef"))["background"], "#ABCDEF")
        self.assertEqual(filename(dict(format="jpeg", bits=8)), "全景图.jpg")
        self.assertEqual(filename(), "全景图.tif")


class EncodingRefusalTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()

    def source(self, name, pixels, **options):
        path = self.root / name
        options.setdefault("iccprofile", self.icc)
        extra = dict(extrasamples="unassalpha") if pixels.shape[-1] == 4 else {}
        tifffile.imwrite(path, pixels, photometric="rgb", **extra, **options)
        return path

    def test_unusable_sources_leave_no_output(self):
        rgba = np.zeros((8, 8, 4), np.uint16)
        two = self.source("two.tif", rgba)
        tifffile.imwrite(two, rgba, photometric="rgb", append=True)
        lab = ImageCms.ImageCmsProfile(ImageCms.createProfile("LAB")).tobytes()
        cases = dict(pages=two, channels=self.source("rgb.tif", rgba[..., :3]),
                     untagged=self.source("bare.tif", rgba, iccprofile=None),
                     lab=self.source("lab.tif", rgba, iccprofile=lab),
                     damaged=self.source("bad.tif", rgba, iccprofile=b"not a profile"))
        for name, path in cases.items():
            target = self.root / f"{name}.png"
            with self.subTest(name), self.assertRaises(ValueError):
                encode_panorama(path, target, dict(format="png", bits=8))
            self.assertFalse(target.exists())

    def test_cancelled_png_and_existing_destination(self):
        source = self.source("a.tif", np.zeros((8, 8, 4), np.uint16))
        target = self.root / "a.png"
        with self.assertRaises(InterruptedError):
            encode_panorama(source, target, dict(format="png", bits=8), cancelled=lambda: True)
        self.assertFalse(target.exists())
        target.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            encode_panorama(source, target, dict(format="png", bits=8))
        self.assertEqual(b"keep", target.read_bytes())

    def test_colour_conversion_time_is_reported(self):
        source = self.source("a.tif", np.zeros((8, 8, 4), np.uint16))
        timings = {}
        encode_panorama(source, self.root / "a.png", dict(format="png", bits=8), timings=timings)
        self.assertGreaterEqual(timings["color_conversion_s"], 0)

    def test_display_window_matches_the_chosen_output(self):
        from meteor_align.panorama_encoding import display_output_window

        pixels = np.zeros((2, 2, 4), np.uint16)
        pixels[0] = [13107, 13107, 13107, 65535]
        plain = display_output_window(pixels, False, self.icc, None)
        self.assertEqual([51, 51, 51, 255], plain[0, 0].tolist())
        jpeg = display_output_window(pixels, False, self.icc, dict(format="jpeg", bits=8, background="#FF0000"))
        self.assertEqual([255, 0, 0], jpeg[1, 0, :3].tolist())
        linear = display_output_window(pixels, True, self.icc, dict(format="png", bits=8))
        self.assertGreater(int(linear[0, 0, 0]), 100)
        self.assertEqual(13107, pixels[0, 0, 0])


if __name__ == '__main__':
    unittest.main()
