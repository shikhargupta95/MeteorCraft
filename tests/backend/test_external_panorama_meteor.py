"""Projection discovery, independent source verification and external chart reuse."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import tifffile

from meteor_align import external_panorama as panorama
from meteor_align.project import signature
from meteor_align.stitch_meteor import chart_pixels, forward
from meteor_align.stitch_stars import camera_rays, external_peaks


def stars_on_canvas(size, pixels, magnitude):
    w, h = size
    data = np.full((h, w, 4), 1400, np.uint16)
    data[..., 3] = 65535
    y, x = np.mgrid[-3:4, -3:4]
    for (cx, cy), mag in zip(pixels, magnitude):
        if not (5 < cx < w - 5 and 5 < cy < h - 5):
            continue
        ix, iy = np.rint([cx, cy]).astype(int)
        amplitude = 55000 * 10**(-.18 * mag)
        spot = amplitude * np.exp(-((ix + x - cx)**2 + (iy + y - cy)**2) / 1.7)
        patch = data[iy-3:iy+4, ix-3:ix+4, :3]
        np.maximum(patch, (1400 + spot[..., None]).astype(np.uint16), out=patch)
    # Even an exceptionally bright feature under zero alpha is never a star.
    data[:20, :, 3] = 0
    data[8:11, w//2:w//2+3, :3] = 65535
    return data


class ExternalPanoramaMeteorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(307)
        cls.photo = dict(kind="equidistant", size=[920, 660], focal=460,
                         params=[0.] * 8, orientation=Rotation.from_euler("zyx", [42, 12, 8], degrees=True).as_matrix().tolist())
        cls.points = rng.uniform([20, 20], [900, 640], (150, 2))
        rays = camera_rays(cls.points, np.asarray(cls.photo["size"]), cls.photo["kind"],
                           cls.photo["focal"], np.zeros(8))
        cls.world = rays @ cls.photo["orientation"]
        cls.hip = np.arange(11001, 11001 + len(rays))
        cls.mag = rng.uniform(1., 4.4, len(rays))
        table = np.column_stack((np.zeros((len(rays), 2)), cls.world, cls.mag))
        cls.catalog = SimpleNamespace(star_table=table, star_catalog_IDs=cls.hip)
        cls.seeds = np.flatnonzero(cls.hip % 4 != 0)[:8]

    def make_record(self, folder, kind):
        size = [960, 960] if kind == 4 else [1100, 660]
        chart = dict(kind=kind, scale=640 if kind == 4 else 410,
                     center=[size[0] / 2 + 24, size[1] / 2 - 17], size=size,
                     pose=(Rotation.from_euler("yx", [9, -5], degrees=True).as_matrix() @ self.photo["orientation"]).tolist())
        target = chart_pixels(self.world, chart)
        path = Path(folder) / f"panorama-{kind}.tif"
        tifffile.imwrite(path, stars_on_canvas(size, target, self.mag), photometric="rgb", extrasamples="unassalpha")
        return dict(flavor="external", size=size, image=str(path), image_signature=signature(path)), target

    def solve(self, record, photo=None, points=None):
        solved = (photo or self.photo, self.points if points is None else points, self.seeds)
        with patch.object(panorama, "engine", return_value=self.catalog), patch.object(panorama, "solve_photo", return_value=solved):
            return panorama.solve("source-frame.tif", record, lambda: False, lambda _: None)

    def test_identifies_projection_and_measures_independent_stars(self):
        with TemporaryDirectory() as folder:
            for kind in (4, 2, 5, 1, 0, 6):
                with self.subTest(projection=kind):
                    record, expected = self.make_record(folder, kind)
                    model, quality, chart = self.solve(record)
                    self.assertEqual(chart["kind"], kind)
                    self.assertGreaterEqual(quality["holdout_stars"], 12)
                    self.assertLess(quality["holdout_p95_px"], .45)
                    actual = forward(self.points, model)
                    np.testing.assert_allclose(actual, expected, atol=.45)
                    hip = {s["hip"] for s in model["holdout"]}
                    self.assertFalse(hip.intersection(s["hip"] for s in model["original_pairs"]))
                    self.assertFalse(hip.intersection(model["seed_hip"]))
                    peaks, _ = external_peaks(record["image"], lambda: False)
                    excluded = set(chart["fit_peak_indices"])
                    for star in model["holdout"]:
                        i = np.argmin(np.linalg.norm(peaks - star["target"], axis=1))
                        self.assertNotIn(i, excluded)
                    self.assertTrue((peaks[:, 1] > 19).all())

    def test_new_frame_reuses_saved_chart_and_verifies_its_own_stars(self):
        with TemporaryDirectory() as folder:
            record, _ = self.make_record(folder, 4)
            _, _, chart = self.solve(record)
            record["external_chart"] = json.loads(json.dumps(chart))
            with patch.object(panorama, "discover", side_effect=AssertionError("chart was refit")):
                roll = Rotation.from_euler("z", 6, degrees=True).as_matrix()
                second_photo = {**self.photo, "orientation": (roll.T @ self.photo["orientation"]).tolist()}
                center = (np.asarray(self.photo["size"]) - 1) / 2
                second_points = (self.points - center) @ roll[:2, :2] + center
                sample = np.arange(len(self.points)) % 3 != 0
                _, quality, reused = self.solve(record, photo=second_photo, points=second_points[sample])
                self.assertEqual(reused, chart)
                self.assertGreaterEqual(quality["holdout_stars"], 6)
                # The opposite celestial hemisphere has no matching star field.
                other = dict(self.photo, orientation=(-np.asarray(self.photo["orientation"])).tolist())
                with self.assertRaisesRegex(ValueError, "共同星点不足|核对未通过"):
                    self.solve(record, photo=other)

    def test_dense_unrelated_target_peaks_fail_independent_verification(self):
        with TemporaryDirectory() as folder:
            record, _ = self.make_record(folder, 4)
            _, _, chart = self.solve(record)
            rng = np.random.default_rng(44)
            random_peaks = rng.uniform([100, 100], [860, 860], (2500, 2))
            order = np.arange(len(self.points))
            with self.assertRaisesRegex(ValueError, "共同星点不足|核对未通过"):
                panorama.verify_frame(self.photo, self.points, self.seeds, chart, random_peaks,
                                      self.world, self.mag, self.hip, order, order)

    def photo_base(self, folder):
        """A rectilinear single-photo base with lens terms, pointing near the frame."""
        size = [1100, 760]
        turn = Rotation.from_euler("yx", [7, -4], degrees=True).as_matrix()
        model = dict(kind="rectilinear", size=size, focal=620., params=[0, 0, 0, .03, .01, -.012, .06, -.03],
                     orientation=(turn @ self.photo["orientation"]).tolist())
        chart = panorama.photo_chart(model)
        pixels = chart_pixels(self.world, chart)
        seen = np.isfinite(pixels).all(axis=1) & ((pixels > 30) & (pixels < np.asarray(size) - 30)).all(axis=1)
        path = Path(folder) / "single-photo.tif"
        tifffile.imwrite(path, stars_on_canvas(size, pixels[seen], self.mag[seen]), photometric="rgb", extrasamples="unassalpha")
        record = dict(flavor="external", size=size, image=str(path), image_signature=signature(path))
        return record, model, pixels[seen], seen

    def test_photo_chart_reproduces_the_camera_model_with_lens_terms(self):
        with TemporaryDirectory() as folder:
            _, model, pixels, seen = self.photo_base(folder)
        chart = panorama.photo_chart(model)
        world = camera_rays(pixels, np.asarray(model["size"], float), "rectilinear", model["focal"],
                            np.asarray(model["params"])) @ np.asarray(model["orientation"])
        np.testing.assert_allclose(world, self.world[seen], atol=1e-9)
        np.testing.assert_allclose(chart_pixels(world, chart), pixels, atol=1e-6)
        self.assertIsNone(panorama.photo_chart({**model, "kind": "equidistant"}))

    def test_a_model_fitting_only_part_of_the_image_is_not_a_photo_chart(self):
        rng = np.random.default_rng(5)
        size = [3000, 1000]  # a wide panorama; the bottom band is ground with no stars
        stars = rng.uniform([0, 0], [3000, 700], (400, 2))
        everywhere = np.arange(len(stars))
        left_only = np.flatnonzero(stars[:, 0] < 1500)
        self.assertTrue(panorama._covers(stars, everywhere, size))
        self.assertFalse(panorama._covers(stars, left_only, size))

    def test_lens_terms_never_fold_outside_rays_back_onto_the_photo(self):
        # external-pano.tif's solve: the lens curve turns at 51.5 degrees undistorted, a ray ~43 degrees off
        # axis; the photo's corners are at ~42 degrees. Rays beyond the turn must not map onto the photo.
        chart = dict(kind=0, size=[6048, 4024], center=[3023.5, 2011.5], scale=3358., pose=np.eye(3).tolist(),
                     distortion=[.1068, -.3862])
        off_axis = np.deg2rad([10., 30., 42., 45., 60.])
        rays = np.column_stack([np.sin(off_axis), np.zeros(5), np.cos(off_axis)])
        pixels = chart_pixels(rays, chart)
        self.assertTrue(np.isfinite(pixels[:3]).all())
        self.assertTrue(np.isnan(pixels[3:]).all())
        from meteor_align.stitch_meteor import chart_rays
        np.testing.assert_allclose(chart_rays(pixels[:3], chart), rays[:3], atol=1e-9)

    def test_single_photo_base_is_charted_from_its_own_solve(self):
        with TemporaryDirectory() as folder:
            record, model, pixels, seen = self.photo_base(folder)
            solved = {record["image"]: (model, pixels, self.seeds)}
            frame = (self.photo, self.points, self.seeds)
            with (patch.object(panorama, "engine", return_value=self.catalog),
                  patch.object(panorama, "solve_photo", side_effect=lambda path, _: solved.get(path, frame)),
                  patch.object(panorama, "discover", side_effect=AssertionError("a single photo needs no discovery"))):
                result, quality, chart = panorama.solve("source-frame.tif", record, lambda: False, lambda _: None)
            self.assertEqual(chart["distortion"], model["params"][6:8])
            self.assertGreaterEqual(quality["holdout_stars"], 5)
            self.assertLess(quality["holdout_p95_px"], .1)
            np.testing.assert_allclose(forward(self.points[seen], result), pixels, atol=.1)
            held = {tuple(row["source"]) for row in result["holdout"]}
            self.assertFalse(held.intersection(tuple(row["source"]) for row in result["original_pairs"]))
            record["external_chart"] = json.loads(json.dumps(chart))
            self.assertEqual(panorama.verified_chart(record), record["external_chart"])
            for changed in (dict(kind=4), dict(distortion=[.9, 0.]), dict(distortion=[0.]),
                            dict(stars=[[1., 2.]]), dict(stars=[[float("nan"), 1.]] * 20)):
                self.assertIsNone(panorama.verified_chart({**record, "external_chart": {**chart, **changed}}))

    def test_blank_target_and_invalid_saved_models_are_rejected(self):
        with TemporaryDirectory() as folder:
            record, _ = self.make_record(folder, 2)
            _, _, chart = self.solve(record)
            for changed in (dict(kind=99), dict(image_signature=["other"]),
                            dict(verification={}), dict(fit_peak_indices=[-1]),
                            dict(verification={**chart["verification"], "training_stars": float("nan")}), dict(scale=-3), dict(pose=np.zeros((3, 3)).tolist())):
                self.assertIsNone(panorama.verified_chart({**record, "external_chart": {**chart, **changed}}))
            image = Path(record["image"])
            tifffile.imwrite(image, np.zeros((660, 1100, 3), np.uint8), photometric="rgb")
            record["image_signature"] = signature(image)
            with self.assertRaisesRegex(ValueError, "星点不足"):
                self.solve(record)

    def test_saved_chart_with_damaged_fields_is_ignored(self):
        size = [1000, 500]
        record = dict(size=size, image_signature=["a", 1, 2])
        quality = dict(training_stars=20, holdout_stars=8, holdout_median_px=.2, holdout_p95_px=.5)
        chart = dict(kind=2, size=size, scale=300., center=[500, 250], pose=np.eye(3).tolist(),
                     verification=quality, image_signature=["a", 1, 2])
        read = lambda **changed: panorama.verified_chart({**record, "external_chart": {**chart, **changed}})
        self.assertIsNotNone(read())
        self.assertIsNone(panorama.verified_chart(record))
        stars = [[float(i), float(i)] for i in range(20)]
        photo = dict(kind=0, distortion=[0., 0.], stars=stars)
        self.assertIsNotNone(read(**photo))
        lens = dict(camera=["Cam", 20, 1000, 500], params=[1., 0, 0, 0, 0])
        self.assertIsNotNone(read(**photo, lens=lens))
        for broken in (dict(params=[1., .5, 0, 0, 0]), dict(params=[0., 0, 0, 0, 0]), dict(camera="Cam")):
            self.assertIsNone(read(**photo, lens={**lens, **broken}))
        self.assertIsNone(read(lens=lens))  # a lens belongs to a single-photo chart only
        self.assertIsNone(read(size=[10, 10]))
        self.assertIsNone(read(center=[1]))
        self.assertIsNone(read(verification=dict(quality, holdout_p95_px=50.)))
        self.assertIsNone(read(verification=None))

    def test_only_rectilinear_photo_models_have_a_photo_chart(self):
        self.assertIsNone(panorama.photo_chart(self.photo))

    def test_bright_pair_search_seeds_a_fit_without_any_triangle_match(self):
        with TemporaryDirectory() as folder:
            record, expected = self.make_record(folder, 4)
            targets, _ = external_peaks(record["image"], lambda: False, limit=2500)
        size = np.asarray(record["size"], float)
        seeds = panorama._global_seed(size, targets, self.world, self.mag, self.hip % 4 != 0, (4,), lambda: False)
        chart = panorama._select_chart(size, seeds, self.world, self.mag, self.hip, targets, (4,), lambda: False)
        self.assertLess(chart["verification"]["holdout_p95_px"], .45)
        model = dict(camera=self.photo, chart=chart)
        np.testing.assert_allclose(forward(self.points, model), expected, atol=.45)

    def test_seeded_chart_grows_from_a_few_user_matched_stars(self):
        with TemporaryDirectory() as folder:
            record, expected = self.make_record(folder, 4)
            targets, _ = external_peaks(record["image"], lambda: False, limit=2500)
        size = np.asarray(record["size"], float)
        pick = self.seeds[:8]
        chart = panorama.seeded_chart(size, self.world[pick], expected[pick], targets, self.world, self.mag, self.hip, (4,))
        self.assertTrue(chart["seeded"])
        np.testing.assert_allclose(forward(self.points, dict(camera=self.photo, chart=chart)), expected, atol=.45)
        with self.assertRaisesRegex(ValueError, "至少选择 6 对"):
            panorama.seeded_chart(size, self.world[pick[:5]], expected[pick[:5]], targets, self.world, self.mag, self.hip, (4,))
        with self.assertRaisesRegex(ValueError, "无法拟合"):
            panorama.seeded_chart(size, self.world[pick], expected[np.roll(pick, 3)], targets, self.world, self.mag, self.hip, (4,))

    def test_seeded_chart_is_a_rough_start_that_the_saved_chart_check_still_accepts(self):
        with TemporaryDirectory() as folder:
            record, expected = self.make_record(folder, 4)
            _, _, chart = self.solve(record)
        unit = max(.7, max(chart["size"]) / 1600)
        rough = {**chart, "seeded": True, "image_signature": record["image_signature"],
                 "verification": dict(training_stars=8, holdout_stars=6, holdout_median_px=2 * unit, holdout_p95_px=6 * unit)}
        self.assertIsNotNone(panorama.verified_chart({**record, "external_chart": rough}))
        strict = {**rough, "seeded": False}
        self.assertIsNone(panorama.verified_chart({**record, "external_chart": strict}))
        wild = {**rough, "verification": dict(rough["verification"], holdout_p95_px=9 * unit)}
        self.assertIsNone(panorama.verified_chart({**record, "external_chart": wild}))

    def test_too_few_stars_or_an_unrelated_sky_give_no_projection(self):
        size = np.array([960, 960])
        ids = np.arange(len(self.points))
        with self.assertRaisesRegex(ValueError, "缺少可靠的共同星点"):
            panorama.discover(size, np.zeros((5, 2)), self.world, self.mag, self.hip, ids, lambda: False)
        peaks = np.random.default_rng(9).uniform(50, 900, (30, 2))
        with self.assertRaisesRegex(ValueError, "缺少可靠的共同星点"):
            panorama.discover(size, peaks, self.world, self.mag, self.hip, ids, lambda: False)
        faint = np.full(len(self.mag), 6.)
        self.assertEqual(panorama._global_seed(size, peaks, self.world, faint, self.hip % 4 != 0,
                                               (4,), lambda: False), [])

    def test_equally_good_projections_are_reported_as_ambiguous(self):
        with TemporaryDirectory() as folder:
            record, _ = self.make_record(folder, 4)
            size = np.asarray(record["size"], float)
            targets, _ = external_peaks(record["image"], lambda: False, limit=2500)
        train = self.hip % 4 != 0
        seeds = panorama._triangle_seeds(self.world[train][:160], targets[:200], size, lambda: False)
        with self.assertRaisesRegex(ValueError, "不足以区分"):
            panorama._select_chart(size, seeds, self.world, self.mag, self.hip, targets, (4, 4), lambda: False)
        self.assertIsNone(panorama._select_chart(size, [], self.world, self.mag, self.hip, targets, (4,), lambda: False))

    def test_pairing_is_empty_without_stars_on_the_canvas(self):
        chart = dict(kind=0, size=[100, 100], center=[50, 50], scale=100., pose=np.eye(3).tolist())
        behind = np.array([[0., 0., -1.]])
        for world in (np.empty((0, 3)), behind):
            targets = np.zeros((2, 2))
            found = panorama._pairs(chart, world, targets, cKDTree(targets), 5)
            self.assertEqual([len(v) for v in found], [0, 0, 0])

    def correction_case(self, distortion, points=96):
        chart = dict(kind=0, size=[1100, 760], center=[550, 380], scale=620., pose=np.eye(3).tolist())
        photo = dict(kind="rectilinear", size=[1100, 760], focal=620., params=[0.] * 8, orientation=np.eye(3).tolist())
        model = dict(camera=photo, chart=chart)
        xy = np.random.default_rng(3).uniform([50, 50], [1050, 710], (points, 2))
        predicted = forward(xy, model)
        panorama._correct_photo(model, xy, predicted + distortion(predicted), np.arange(points))
        return model, xy, predicted

    def test_smooth_residual_is_corrected_only_when_it_generalises(self):
        def bend(xy):
            u = (xy[:, 0] - 550) / 198
            return np.column_stack([.8 * u * u + .5, .4 * u])

        model, xy, predicted = self.correction_case(bend)
        np.testing.assert_allclose(forward(xy, model), predicted + bend(predicted), atol=.05)
        noise = np.random.default_rng(4).normal(0, .2, (96, 2))
        self.assertNotIn("correction", self.correction_case(lambda xy: noise)[0])
        self.assertNotIn("correction", self.correction_case(bend, points=30)[0])
        self.assertNotIn("correction", self.correction_case(lambda xy: bend(xy) * 40)[0])

    def test_solve_refuses_a_base_that_changed(self):
        with TemporaryDirectory() as folder:
            record, _ = self.make_record(folder, 4)
            with self.assertRaisesRegex(ValueError, "重新选择底图"):
                self.solve({**record, "image_signature": ["stale"]})
            real, calls = panorama.signature, []

            def changing(path):
                calls.append(path)
                return real(path) + [1] * (len(calls) > 1)

            with patch.object(panorama, "signature", changing), self.assertRaisesRegex(ValueError, "定位期间"):
                self.solve(record)

    def test_unsolvable_photo_base_and_frames_give_no_chart(self):
        with patch.object(panorama, "solve_photo", side_effect=ValueError("no stars")):
            self.assertIsNone(panorama._photo_base(dict(image="x"), self.world, self.hip, lambda: False))
        with TemporaryDirectory() as folder:
            record, model, pixels, _ = self.photo_base(folder)
        unrelated = np.random.default_rng(8).uniform(30, 700, (200, 2))
        self.assertIsNone(panorama._checked_photo_chart(record, model, unrelated, self.world, self.hip))
        self.assertIsNone(panorama._checked_photo_chart({**record, "size": [1, 1]}, model, pixels,
                                                        self.world, self.hip))

    def saved_chart(self, record, chart, **flags):
        return {**record, "external_chart": json.loads(json.dumps({**chart, **flags}))}

    def test_mode_decides_when_stars_replace_the_catalog_check(self):
        sentinel = ({"star_placed": True}, {"holdout_stars": 9, "holdout_p95_px": 1.})
        with TemporaryDirectory() as folder:
            record, _ = self.make_record(folder, 4)
            _, _, chart = self.solve(record)
            seeded, plain = self.saved_chart(record, chart, seeded=True), self.saved_chart(record, chart)
            for mode, saved, fails, expect in (("auto", plain, True, ValueError), ("catalog", seeded, True, ValueError),
                                               ("auto", seeded, True, sentinel), ("auto", seeded, False, None),
                                               ("stars", plain, False, sentinel)):
                with self.subTest(mode=mode, seeded=saved is seeded, catalog_fails=fails), \
                        patch.object(panorama, "stars_frame", return_value=sentinel) as stars:
                    saved = {**saved, "external_align_mode": mode}
                    if fails:
                        failing = patch.object(panorama, "verify_frame", side_effect=ValueError("rejected"))
                    else:
                        failing = patch.object(panorama, "verify_frame", wraps=panorama.verify_frame)
                    with failing as strict:
                        if expect is ValueError:
                            with self.assertRaises(ValueError):
                                self.solve(saved)
                            stars.assert_not_called()
                        else:
                            model, quality, _ = self.solve(saved)
                            self.assertEqual(stars.called, expect is not None)
                            self.assertEqual(strict.called, mode != "stars")
                            if expect is None:
                                self.assertNotIn("star_placed", model)

    def test_local_windows_shift_forward_and_scale_with_the_chart(self):
        from meteor_align.stitch_meteor_layer import resized_model
        with TemporaryDirectory() as folder:
            record, _ = self.make_record(folder, 4)
            _, _, chart = self.solve(record)
        model = dict(camera=self.photo, chart=chart)
        base = forward(self.points, model)
        centre = base[0]
        delta = np.zeros((6, 2))
        delta[0] = [7, -4]
        model["local"] = [dict(centre=centre.tolist(), scale=500 * .05, delta=delta.tolist())]
        moved = forward(self.points, model) - base
        np.testing.assert_allclose(moved[0], [7, -4], atol=1e-9)
        np.testing.assert_allclose(moved[np.hypot(*(base - centre).T) > 900 * .05], 0, atol=1e-9)
        double = [2 * chart["size"][0], 2 * chart["size"][1]]
        bare = {k: v for k, v in model.items() if k != "local"}
        np.testing.assert_allclose(forward(self.points, resized_model(model, double)) - forward(self.points, resized_model(bare, double)),
                                   2 * moved, atol=.5)   # resize_chart's half-pixel convention moves points in the fade zone
        self.assertEqual(model["local"][0]["scale"], 500 * .05)   # the original is untouched

    def test_candidate_windows_replace_earlier_ones_and_add_their_held_out_stars(self):
        from meteor_align.external_placer import Placement
        chart = dict(kind=4, size=[960, 960], scale=640, center=[504, 463], pose=np.eye(3).tolist())
        model = dict(camera=self.photo, chart=chart, star_placed=True, holdout=[dict(hip=0, source=[1, 1], target=[1, 1], predicted=[1, 1])],
                     local=[dict(centre=[1, 1], scale=25., delta=np.zeros((6, 2)).tolist()),
                            dict(centre=[2, 2], scale=25., delta=np.zeros((6, 2)).tolist(), candidate=True)])
        stars = np.array([[100., 100.], [300., 200.], [500., 300.], [700., 400.]])
        accepted = Placement(True, "gate", 20, .8, .02, np.zeros((6, 2)), np.array([400., 400.]), .05,
                             (np.array([0, 2]), np.array([[1., 1.], [2., 2.]]), np.array([[1., 1.], [2., 2.]])))
        accepted.coef[0], accepted.coef[1], accepted.coef[2] = [400, 400], [25, 0], [0, 25]
        polygons = [np.array([[10., 10.], [20., 20.]])]
        with patch.object(panorama, "_frame_stars", return_value=(stars, np.array([920, 660]))), \
                patch.object(panorama, "_pano_stars", return_value=(stars, np.ones(4))), \
                patch.object(panorama, "place", return_value=accepted), \
                patch.object(panorama, "forward", side_effect=lambda xy, m: np.asarray(xy, float) + 1):
            for _ in range(2):
                placed = panorama.place_candidates("frame.tif", model, "pano.tif", polygons, lambda: False)
        self.assertEqual(placed, [accepted])
        self.assertEqual([bool(w.get("candidate")) for w in model["local"]], [False, True])
        self.assertEqual([bool(r.get("candidate")) for r in model["holdout"]], [False, True, True])
