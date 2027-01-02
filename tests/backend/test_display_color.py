"""Color transfer and metadata propagation in panorama display copies."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import imagecodecs
import numpy as np
from PIL import ImageCms
import tifffile

from meteor_align.display_color import (display_pixels, embedded_profile, matching_blend_profiles, tiff_color_options,
                                        tiff_is_linear_srgb)
from meteor_align.final_export import image_info
from tests.tempcache import cache_root


class DisplayColorTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory(prefix="display-color-", dir=cache_root())
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.rgba = np.broadcast_to(np.uint16([6554, 6554, 6554, 32768]), (48, 64, 4)).copy()
        self.linear = {"producer": "meteor_align_local_v1", "color_encoding": "linear_srgb"}

    def write(self, name, pixels, metadata=None, icc=None):
        path = self.root / name
        extra = {"extrasamples": "unassalpha"} if pixels.shape[2] == 4 else {}
        tags = [] if icc is None else [(34675, "B", len(icc), icc, False)]
        tifffile.imwrite(path, pixels, photometric="rgb", metadata=metadata, extratags=tags, **extra)
        return path

    def test_tiff_display_uses_explicit_transfer_and_linear_alpha(self):
        icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        for name, metadata, profile, expected in (
            ("linear", self.linear, None, 89),
            ("standard", None, icc, 26),
            ("unknown", None, None, 26),
        ):
            with self.subTest(name=name):
                source = self.write(name + ".tif", self.rgba, metadata, profile)
                pixels = tifffile.imread(source)
                linear = tiff_is_linear_srgb(source)
                profile = embedded_profile(source)
                preview = display_pixels(pixels, linear, profile)
                np.testing.assert_array_equal(preview[24, 32], [expected, expected, expected, 128])
                np.testing.assert_array_equal(pixels, self.rgba)

                copy = self.root / (name + "-copy.tif")
                with tifffile.TiffFile(source) as image:
                    color = tiff_color_options(image.pages[0])
                tifffile.imwrite(copy, pixels, photometric="rgb", extrasamples="unassalpha", **color)
                self.assertEqual(embedded_profile(copy), profile)
                self.assertEqual(tiff_is_linear_srgb(copy), linear)
                np.testing.assert_array_equal(tifffile.imread(copy), self.rgba)
                if metadata is not None or profile is not None:
                    self.assertEqual(image_info(copy, allow_alpha=True),
                                     ([64, 48], "linear" if linear else "srgb"))


class DisplayFallbackTests(unittest.TestCase):
    def test_adobe_rgb_is_converted_for_the_screen_with_alpha_intact(self):
        adobe = imagecodecs.cms_profile("adobergb")
        pixels = np.uint16([[[0, 40000, 0, 32768]]])
        with patch.object(ImageCms, "getProfileDescription", return_value="Adobe RGB (1998)"):
            shown = display_pixels(pixels, False, adobe)
        plain = display_pixels(pixels, False)
        self.assertEqual(plain[0, 0, 3], shown[0, 0, 3])
        self.assertNotEqual(plain[0, 0, :3].tolist(), shown[0, 0, :3].tolist())

    def test_unreadable_metadata_is_not_linear_and_unrelated_profiles_do_not_match(self):
        with TemporaryDirectory(dir=cache_root()) as folder:
            path = Path(folder) / "a.tif"
            tifffile.imwrite(path, np.zeros((4, 4, 3), np.uint16), photometric="rgb",
                             metadata=None, description="holiday")
            self.assertFalse(tiff_is_linear_srgb(path))
        self.assertFalse(matching_blend_profiles(b"one", None))
        self.assertFalse(matching_blend_profiles(b"one", b"two"))


if __name__ == '__main__':
    unittest.main()
