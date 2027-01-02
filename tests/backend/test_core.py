"""Relative star alignment and selection export on synthetic star fields."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import tifffile

from meteor_align import core


def star_field(shift=(0, 0), count=90, size=(900, 700), seed=5, alpha=False):
    rng = np.random.default_rng(seed)
    image = np.full((size[1], size[0]), 2000, np.float32)
    image += rng.normal(0, 30, image.shape)
    stars = rng.uniform([40, 40], [size[0] - 60, size[1] - 60], (count, 2)) + shift
    y, x = np.mgrid[-6:7, -6:7]
    for (cx, cy), peak in zip(stars, rng.uniform(5000, 45000, count)):
        ix, iy = int(round(cx)), int(round(cy))
        image[iy-6:iy+7, ix-6:ix+7] += peak * np.exp(-((ix + x - cx)**2 + (iy + y - cy)**2) / 6)
    rgb = np.dstack([image.clip(0, 65535).astype(np.uint16)] * 3)
    if alpha:
        rgb = np.dstack((rgb, np.full(image.shape, 65535, np.uint16)))
    return rgb, stars


class AlignTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def write(self, name, pixels):
        options = dict(extrasamples="unassalpha") if pixels.shape[2] == 4 else {}
        tifffile.imwrite(self.folder / name, pixels, photometric="rgb", **options)
        return self.folder / name

    def test_recovers_a_shift_and_reports_held_out_error(self):
        for alpha in (False, True):
            with self.subTest(alpha=alpha):
                source = self.write("source.tif", star_field(alpha=alpha)[0])
                target = self.write("target.tif", star_field((17, -9), alpha=alpha)[0])
                matrix, metrics = core.align(source, target)
                moved = core.transform_points(matrix, [[300, 300]])[0]
                np.testing.assert_allclose(moved, [317, 291], atol=.3)
                self.assertLess(metrics["holdout_p95_px"], .5)
                self.assertGreaterEqual(metrics["holdout_stars"], 6)

    def test_too_few_stars_ask_for_manual_matching(self):
        dark = self.write("dark.tif", np.zeros((300, 400, 3), np.uint16))
        stars = self.write("stars.tif", star_field()[0])
        with self.assertRaisesRegex(ValueError, "可靠星点不足"):
            core.align(dark, stars)

    def test_saturated_and_fully_transparent_sources_give_no_points(self):
        pixels, _ = star_field(count=10)
        self.assertGreater(len(core.star_points(pixels)), 0)
        self.assertEqual(len(core.star_points(np.full_like(pixels, 65535))), 0)
        clear = np.dstack((pixels, np.zeros(pixels.shape[:2], np.uint16)))
        self.assertEqual(core.read_relative_points(self.write("clear.tif", clear)).shape, (0, 2))


class ExportTests(unittest.TestCase):
    SQUARE = [[[10, 10], [50, 10], [50, 50], [10, 50]]]

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        pixels = np.full((60, 80, 3), 30000, np.uint16)
        tifffile.imwrite(self.folder / "a.tif", pixels, photometric="rgb")
        rgba = np.dstack((pixels // 2, np.full((60, 80), 32768, np.uint16)))
        tifffile.imwrite(self.folder / "b.tif", rgba, photometric="rgb", extrasamples="unassalpha")

    def region(self, matrix=np.eye(3), name="a.tif", **keywords):
        out = self.folder / "out"
        report = core.export_region(self.folder / name, matrix, (80, 60), self.SQUARE, 0,
                                    out / "rgba.tif", out / "mask.tif", **keywords)
        return report, tifffile.imread(out / "rgba.tif"), tifffile.imread(out / "mask.tif")

    def test_selection_alpha_validates_and_expands(self):
        with self.assertRaisesRegex(ValueError, "0–200"):
            core.selection_alpha((80, 60), self.SQUARE, 0, 1.5)
        with self.assertRaisesRegex(ValueError, "未覆盖"):
            core.selection_alpha((80, 60), [], 0)
        plain, _ = core.selection_alpha((80, 60), self.SQUARE, 0)
        wide, alpha = core.selection_alpha((80, 60), self.SQUARE, 4, 5)
        self.assertEqual((plain[5, 30], wide[5, 30]), (0, 1))
        self.assertLess(alpha[5, 30], 1)

    def test_region_export_keeps_colour_and_matches_mask_to_alpha(self):
        report, rgba, mask = self.region()
        self.assertEqual(report["canvas_status"], "inside")
        np.testing.assert_array_equal(rgba[..., 3], mask)
        self.assertEqual(rgba[30, 30].tolist(), [30000, 30000, 30000, 65535])
        self.assertEqual(rgba[55, 70].tolist(), [0, 0, 0, 0])
        with self.assertRaises(FileExistsError):
            self.region()

    def test_region_export_reports_clipping_and_honours_source_alpha(self):
        report, rgba, _ = self.region(np.array([[1., 0, 50], [0, 1, 0], [0, 0, 1]]), "b.tif")
        self.assertEqual(report["canvas_status"], "clipped")
        self.assertAlmostEqual(int(rgba[30, 70, 3]), 32768, delta=2)
        self.assertEqual(rgba[30, 70, 0], 15000)

    def test_cancelled_region_export_raises(self):
        with self.assertRaises(InterruptedError):
            self.region(cancelled=lambda: True)

    def test_curved_mapping_only_samples_inside_its_bounds(self):
        class Mapping:
            def with_offset(self, x, y):
                self.offset = np.array([x, y])
                return self

            def forward(self, points):
                return points

            def inverse(self, points):
                return points - self.offset

            def target_bounds(self, boundary, size):
                return 0, 0, 0, 0

        _, rgba, _ = self.region(Mapping())
        self.assertFalse(rgba.any())

    def merged(self, items, **keywords):
        base = dict(polygons=self.SQUARE, feather_px=0, matrix=np.eye(3).tolist())
        sources = [{**base, "path": self.folder / item["path"], **{k: v for k, v in item.items() if k != "path"}}
                   for item in items]
        return core.export_merged(sources, (80, 60), self.folder / "m" / "rgba.tif",
                                  self.folder / "m" / "mask.tif", **keywords)

    def test_merged_layers_composite_in_list_order(self):
        messages = []
        results = self.merged([dict(id="below", path="a.tif"), dict(id="above", path="b.tif"),
                               dict(id="off", path="missing", enabled=False)], progress=messages.append)
        self.assertEqual([r["canvas_status"] for r in results["sources"]], ["inside", "inside"])
        self.assertEqual(len(messages), 2)
        pixel = tifffile.imread(self.folder / "m" / "rgba.tif")[30, 30]
        self.assertAlmostEqual(int(pixel[0]), 30000 // 2 + 30000 // 4, delta=3)
        self.assertEqual(pixel[3], 65535)
        with self.assertRaises(FileExistsError):
            self.merged([dict(id="below", path="a.tif")])

    def test_cancelled_or_empty_merge_leaves_no_final_file(self):
        with self.assertRaisesRegex(ValueError, "至少勾选"):
            self.merged([dict(id="x", path="a.tif", enabled=False)])
        with self.assertRaises(InterruptedError):
            self.merged([dict(id="x", path="a.tif")], cancelled=lambda: True)
        self.assertFalse((self.folder / "m" / "rgba.tif").exists())

    def test_huge_canvas_is_refused_before_writing(self):
        with self.assertRaisesRegex(ValueError, "大小限制"):
            core.export_merged([dict(id="x")], (30000, 20000), self.folder / "h.tif", self.folder / "h-mask.tif")
        self.assertFalse((self.folder / "h.tif").exists())


if __name__ == "__main__":
    unittest.main()
