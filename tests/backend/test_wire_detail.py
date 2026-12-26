"""Safety checks for the optional measured line repair."""
import copy
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import tifffile

from meteor_align.panorama import StereoCanvas
from meteor_align.wire_detail import _repair, apply, normalize_records


def record_for():
    canvas = StereoCanvas([0, 0], [-.66, -.35], .005, [230, 170])
    record = dict(
        version=1,
        canvas=canvas.payload(),
        region=[18, 27, 207, 142],
        source_id="mixed-a",
        star_source_ids=["mixed-a", "mixed-b"],
        columns=[35, 95, 155, 188],
        ground_rows=[[61, 57, 53, 51], [101, 97, 93, 91]],
        sky_rows=[[70, 70, 70, 70], [110, 110, 110, 110]],
    )
    return canvas, record


class WireDetailTests(unittest.TestCase):
    def test_rejects_bad_canvas_invalid_guides_and_reused_star_observation(self):
        _, record = record_for()
        self.assertEqual(normalize_records(None), [])
        self.assertEqual(normalize_records([record]), [record])
        for label, changes in (
            ("nonfinite", {"canvas": dict(record["canvas"], units_per_pixel=float("nan"))}),
            ("nested", {"canvas": dict(record["canvas"], projection="scaled_native_v1", base=[])}),
            ("bad guide", {"ground_rows": [[61, 99, 53, 51], [101, 97, 93, 91]]}),
            ("duplicate observations", {"star_source_ids": ["mixed-a", "mixed-a"]}),
        ):
            with self.subTest(label=label), self.assertRaises(ValueError):
                normalize_records([dict(record, **changes)])

    def test_distinguishes_missing_source_from_small_draft(self):
        canvas, record = record_for()
        rgb = np.ones((170, 230, 3), np.float32)
        matte = np.zeros(rgb.shape[:2], np.float32)
        flags = np.ones(matte.shape, bool)
        project = {
            "sources": [
                dict(id="mixed-a", content_role="mixed", astrometry={"valid": True}),
                dict(id="mixed-b", content_role="mixed", astrometry={"valid": True}),
            ],
        }
        sources = {"poses": {"mixed-a": np.eye(3)}}
        unbound = apply(rgb, rgb, matte, flags, canvas,
                        [dict(record, source_id="missing")], project, sources)
        self.assertEqual(unbound["records"][0]["status"], "source_unavailable")
        draft = StereoCanvas([0, 0], [-.66, -.35], .01, [115, 85])
        skipped = apply(rgb, rgb, matte, flags, draft, [record], project, sources)
        self.assertEqual(skipped["records"][0]["status"], "native_canvas_required")
        np.testing.assert_array_equal(rgb, np.ones_like(rgb))

    def test_restores_only_paired_measured_lines_and_preserves_observed_peak(self):
        _, record = record_for()
        h, w = 170, 230
        sky = np.full((h, w, 3), 39000., np.float32)
        observed = sky.copy()
        yy, xx = np.mgrid[:h, :w]
        for rows in record["ground_rows"]:
            guide = np.interp(np.arange(w), record["columns"], rows)
            observed[np.abs(yy - guide[None]) < 1.2] = 26000.
        for rows in record["sky_rows"]:
            sky[np.abs(yy - rows[0]) < 1.2] = 26000.
        # Entire columns without a reproducible ghost cannot write a truth line.
        sky[:, 126:157] = 39000.
        sky[58, 81] = 53000.
        sky_copy = copy.deepcopy(sky)
        cover = np.ones((h, w), bool)
        cover[:, 45] = False
        matte = np.zeros((h, w), np.float32)
        matte[:, 171:] = 1.
        result = sky.copy()
        report = _repair(result, sky, observed, matte, cover, np.ones_like(cover),
                         [(sky, np.ones_like(cover)), (sky_copy, np.ones_like(cover))],
                         record, (0, 0))
        self.assertEqual(report["status"], "applied")
        self.assertLess(result[59, 61, 1], 34000.)
        self.assertGreater(result[70, 61, 1], 34000.)
        np.testing.assert_array_equal(result[:, :35], sky[:, :35])
        np.testing.assert_array_equal(result[:, 135:148], sky[:, 135:148])
        np.testing.assert_array_equal(result[:, 171:], sky[:, 171:])
        np.testing.assert_array_equal(result[:, 45], sky[:, 45])
        np.testing.assert_array_equal(result[58, 81], sky[58, 81])
        np.testing.assert_array_equal(sky, sky_copy)
        self.assertTrue(np.all(result < 65535.))


    def test_v2_uses_measured_star_profile_and_never_writes_uncovered_pixels(self):
        _, previous = record_for()
        record = dict(previous, version=2)
        self.assertEqual(normalize_records([record]), [record])
        yy, xx = np.mgrid[:170, :230]
        true_y = np.interp(np.arange(230), record["columns"], record["ground_rows"][0])
        sky = np.full((170, 230, 3), 39000., np.float32)
        original = sky.copy()
        for rows in record["ground_rows"]:
            guide = np.interp(np.arange(230), record["columns"], rows)
            original[np.abs(yy - guide[None]) < 1.2] = 26000.
        for rows in record["sky_rows"]:
            sky[np.abs(yy - rows[0]) < 1.2] = 26000.
        matte = np.zeros(sky.shape[:2], np.float32)
        cover = np.ones(matte.shape, bool)
        cover[:, 45] = False
        visible = np.ones_like(cover)

        # The real slanted line runs across a compact stellar core, with wings
        # recorded independently in both sky observations.
        star_x = 95
        star_y = int(true_y[star_x])
        star = 7000 * np.exp(-((yy - star_y)**2 + (xx - star_x)**2) / 2.)
        observed = (sky + star[..., None]).astype(np.float32)
        star_result, background_result = observed.copy(), sky.copy()
        report = _repair(star_result, observed, original, matte, cover, visible,
                         [(observed, visible), (observed.copy(), visible)], record, (0, 0))
        _repair(background_result, sky, original, matte, cover, visible,
                [(sky, visible), (sky.copy(), visible)], record, (0, 0))
        self.assertEqual(report["status"], "applied")
        self.assertGreaterEqual(report["preserved_star_pixels"], 5)
        self.assertLess(background_result[star_y, star_x, 0], 34000.)
        self.assertGreater(background_result[70, star_x, 0], 37000.)
        self.assertGreater(star_result[star_y, star_x, 0] - background_result[star_y, star_x, 0], 6300.)
        np.testing.assert_array_equal(star_result[:, 45], observed[:, 45])
        np.testing.assert_array_equal(star_result[:, :35], observed[:, :35])
        self.assertTrue(np.all(star_result < 65535.))

        skipped = observed.copy()
        partition = xx < star_x
        report = _repair(skipped, observed, original, matte, cover, visible,
                         [(observed, partition), (observed, ~partition)], record, (0, 0))
        self.assertEqual(report["status"], "insufficient_star_evidence")
        np.testing.assert_array_equal(skipped, observed)



class WireApplyTests(unittest.TestCase):
    """apply() end to end: the ground camera and both star exposures sample the confirmed canvas exactly."""

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.canvas, self.record = record_for()
        yy = np.mgrid[:170, :230][0]
        self.sky = np.full((170, 230, 3), 39000., np.float32)
        ground_photo = self.sky.copy()
        for rows in self.record["ground_rows"]:
            guide = np.interp(np.arange(230), self.record["columns"], rows)
            ground_photo[np.abs(yy - guide[None]) < 1.2] = 26000.
        for rows in self.record["sky_rows"]:
            self.sky[np.abs(yy - rows[0]) < 1.2] = 26000.
        self.sources = []
        for name, pixels in (("mixed-a", ground_photo), ("mixed-b", self.sky), ("star", self.sky)):
            path = self.folder / (name + ".tif")
            tifffile.imwrite(path, pixels.astype(np.uint16), photometric="rgb")
            self.sources.append(dict(id=name, path=str(path), content_role="mixed", astrometry={"bound": True}))
        self.record["star_source_ids"] = ["mixed-b", "star"]

        def pixels(directions, ground, source):
            angles = np.c_[np.degrees(np.arctan2(directions[:, 1], directions[:, 0])) % 360,
                           np.degrees(np.arcsin(directions[:, 2]))]
            return self.canvas.sky_to_pixel_points(angles)

        for target, value in (("meteor_align.ground_camera.pixels", pixels),
                              ("meteor_align.astrometry.bound_model",
                               lambda *_: Mock(sky_to_pixel_points=self.canvas.sky_to_pixel_points))):
            patcher = patch(target, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def apply(self, records, **keywords):
        rgb = self.sky.copy()
        matte = np.zeros((170, 230), np.float32)
        report = apply(rgb, self.sky, matte, np.ones(matte.shape, bool), self.canvas, records,
                       dict(sources=self.sources), dict(poses={"mixed-a": np.eye(3)}), **keywords)
        return rgb, report

    def test_repairs_the_region_from_the_source_photographs(self):
        rgb, report = self.apply([self.record])
        self.assertEqual(report["records"][0]["status"], "applied")
        self.assertGreater(report["changed_pixels"], 0)
        self.assertEqual(report["supported_pixels"], report["records"][0]["supported_pixels"])
        self.assertGreater(rgb[70, 61, 1], 34000.)  # the projected sky line is lifted
        self.assertLess(rgb[59, 61, 1], 34000.)  # the measured ground line is restored
        np.testing.assert_array_equal(rgb[:, :35], self.sky[:, :35])

    def test_unconfirmed_evidence_leaves_the_render_untouched(self):
        version2 = dict(self.record, version=2)
        for name, record, keywords in (
                ("no probability folder", version2, {}),
                ("no probability files", version2, dict(probability_folder=self.folder)),
                ("unsafe name", dict(version2, star_source_ids=["mixed-b", "../star"]),
                 dict(probability_folder=self.folder))):
            if name == "unsafe name":
                self.sources.append(dict(self.sources[-1], id="../star"))
            with self.subTest(name):
                rgb, report = self.apply([record], **keywords)
                self.assertEqual(report["records"][0]["status"], "insufficient_star_evidence")
                np.testing.assert_array_equal(rgb, self.sky)

    def test_second_version_samples_the_bound_sky_mattes(self):
        for item in self.sources:
            np.save(self.folder / (item["id"] + "-prob.npy"), np.ones((170, 230), np.float32))
        rgb, report = self.apply([dict(self.record, version=2)], probability_folder=self.folder)
        self.assertEqual(report["records"][0]["status"], "applied")
        self.assertEqual(report["changed_pixels"] > 0, not np.array_equal(rgb, self.sky))

    def test_too_little_overlap_or_line_is_reported(self):
        flags = np.ones((170, 230), bool)
        observations = [(self.sky, flags), (self.sky, flags)]
        empty = np.zeros((170, 230), np.float32)
        rgb = self.sky.copy()
        matte = np.ones_like(empty)
        report = _repair(rgb, self.sky, self.sky, matte, flags, flags, observations, self.record, (0, 0))
        self.assertEqual(report["status"], "insufficient_overlap")
        report = _repair(rgb, self.sky, np.full_like(self.sky, 39000.), empty, flags, flags, observations,
                         self.record, (0, 0))
        self.assertEqual(report["status"], "insufficient_line_evidence")
        np.testing.assert_array_equal(rgb, self.sky)

    def test_each_malformed_record_is_rejected(self):
        record = self.record
        for label, changes in (
                ("extra key", {"note": 1}), ("version", {"version": 3}), ("canvas type", {"canvas": 1}),
                ("region type", {"region": [0, 0, 1.5, 4]}), ("region size", {"region": [0, 0, 8, 8]}),
                ("columns", {"columns": [35, 36, 155, 188]}), ("one row set", {"ground_rows": record["ground_rows"][:1]}),
                ("row outside", {"sky_rows": [[1, 1, 1, 1], [110, 110, 110, 110]]})):
            with self.subTest(label), self.assertRaises(ValueError):
                normalize_records([dict(record, **changes)])
        with self.assertRaisesRegex(ValueError, "两处"):
            normalize_records([record] * 3)
        with self.assertRaisesRegex(ValueError, "互相独立"):
            normalize_records([record, record])

if __name__ == "__main__":
    unittest.main()
