"""Hα registration on an adopted panorama: seeding, fine measurement and delivery rendering."""
from collections import namedtuple
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from meteor_align import ha_panorama, ha_recipe, partitioned_panorama
from meteor_align.project import signature
from test_ha_recipe import ICC, Ref


def star_field(size=900, count=5000, seed=0):
    rng = np.random.default_rng(seed)
    image = rng.normal(1000, 10, (size, size)).astype(np.float32)
    gy, gx = np.mgrid[-4:5, -4:5]
    for x, y, flux in zip(rng.uniform(5, size - 6, count), rng.uniform(5, size - 6, count),
                          rng.uniform(2000, 40000, count)):
        ix, iy = int(x), int(y)
        image[iy - 4:iy + 5, ix - 4:ix + 5] += flux * np.exp(-((gx + ix - x) ** 2 + (gy + iy - y) ** 2) / 3.)
    return image.clip(0, 65535).astype(np.uint16)


class Seams:
    """Renders crops of a fixed picture, as the adopted seam renderer would."""
    def __init__(self, picture):
        self.picture, self.sizes, self.boxes = picture, [], []

    def renderer(self, composition, size, paths):
        self.sizes.append(size)
        seams = self

        class Renderer:
            _crop_box = (0, 0, 1, 1)
            signatures = ["signatures"]

            def render(self, folder, box, cancelled, budget=None, *, observe=None, include_margin=False):
                left, top, right, bottom = box
                seams.boxes.append(box)
                return seams.picture[top:bottom, left:right].copy()
        return Renderer()


class Folder(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)


class PanoramaTest(Folder):
    def setUp(self):
        super().setUp()
        self.files = {}
        for name in ("preview.tif", "layout.pto", "first.tif", "archive.npz"):
            path = self.root / name
            path.write_bytes(name.encode())
            self.files[name] = path
        stamps = {name: signature(path) for name, path in self.files.items()}
        self.record = dict(image=str(self.files["preview.tif"]), size=[48, 32],
                           image_signature=stamps["preview.tif"], preview_ownership=stamps["archive.npz"])
        self.seams = Seams(np.dstack([np.full((64, 96), 7, np.uint16)] * 4))
        for target in (patch.object(ha_panorama.stitch_meteor, "geometry", return_value=(
                           dict(chart=1), self.files["layout.pto"], [stamps["layout.pto"], stamps["first.tif"]])),
                       patch.object(ha_panorama, "_native_size", return_value=(96, 64)),
                       patch.object(ha_panorama.target_sky, "coordinates",
                                    side_effect=lambda composition, size: (96 / size[0], np.array([1., 2.]))),
                       patch.object(ha_panorama.PreviewSeams, "restore",
                                    side_effect=lambda *args: self.seams)):
            target.start()
            self.addCleanup(target.stop)

    def panorama(self):
        return ha_panorama.Panorama(self.record, lambda: False, self.root)

    def test_binds_inputs_and_renders_patches_on_the_native_canvas(self):
        ref = self.panorama()
        self.assertEqual((ref.native, ref.preview, ref.paths), ((96, 64), (48, 32), [self.files["first.tif"]]))
        self.assertEqual(ref.patch([4, 6, 14, 26]).shape, (20, 10, 4))
        ref.patch([0, 0, 8, 8])
        self.assertEqual(self.seams.sizes, [(96, 64)])  # one native renderer is reused
        with patch.object(ha_panorama.desktop_stitch, "_input_details", return_value=(None, None)), \
             patch("meteor_align.display_color.display_pixels", side_effect=lambda pixels, *a: pixels + 1):
            self.assertEqual(ref.display_patch([0, 0, 2, 2])[0, 0, 0], 8)
        pitch, offset = ref.map_grid((48, 32))
        self.assertEqual(pitch, 2.)
        np.testing.assert_allclose(offset, [0, 0])

    def test_changed_input_or_missing_seams_are_refused(self):
        ref = self.panorama()
        self.files["first.tif"].write_bytes(b"a different length")
        with self.assertRaises(ValueError):
            ref.patch([0, 0, 2, 2])
        self.files["first.tif"].write_bytes(b"first.tif")
        with self.assertRaises(ValueError):
            self.panorama()
        self.record["preview_ownership"] = None
        with patch.object(ha_panorama.PreviewSeams, "restore", return_value=None), \
             patch.object(ha_panorama.stitch_meteor, "geometry",
                          return_value=({}, self.files["layout.pto"], [signature(self.files["layout.pto"])])):
            ref = self.panorama()
        with self.assertRaisesRegex(ValueError, "接缝"):
            ref.renderer((96, 64))


Coarse = namedtuple("Coarse", "record native native_grid ref_path")


class CoarseTest(unittest.TestCase):
    sphere = dict(camera="camera", chart="chart")

    def setUp(self):
        self.ref = type("Ref", (), dict(
            record={}, chart={}, composition=b"pto", preview=(100, 80), path=Path("preview"),
            native=(1000, 800), native_grid=(2., np.array([3., 4.])), cancelled=lambda self: False,
            check=lambda self: None))()
        self.source = np.array([(x, y) for x in (50, 150, 250, 350, 450, 550, 650, 850) for y in (60, 160, 260, 360, 460, 660)], float)
        self.pairs = [dict(source=s.tolist(), target=(s + [10, 5]).tolist()) for s in self.source]
        target = patch.object(ha_panorama.ha_image, "ha_size", return_value=(900, 700))
        target.start()
        self.addCleanup(target.stop)

    def camera(self, error):
        return patch.object(ha_panorama.stitch_meteor, "fit_camera_candidate",
                            return_value=(self.sphere, dict(holdout_p95_px=error)))

    def test_trusted_manual_camera_becomes_a_sphere_model(self):
        with self.camera(1.) as fit:
            model, metrics, seeds = ha_panorama.coarse(self.ref, dict(path="ha"), self.pairs)
        self.assertEqual((model["kind"], model["camera"], model["pitch"], model["offset"]),
                         ("sphere", "camera", 2., [3., 4.]))
        np.testing.assert_allclose(seeds, self.source)
        np.testing.assert_allclose(fit.call_args.args[1], (self.source + [10, 5]) * 2 + [3, 4])

    def test_untrusted_manual_camera_falls_back_to_a_local_mesh(self):
        with self.camera(9.), patch.object(ha_panorama.ha_local_warp, "fit_local_warp",
                                           return_value=("mesh", "metrics")) as fit:
            model, metrics, seeds = ha_panorama.coarse(self.ref, dict(path="ha"), self.pairs)
        self.assertEqual((model, metrics), ("mesh", "metrics"))
        predicted = fit.call_args.args[0](self.source)
        np.testing.assert_allclose(predicted, self.source + [10, 5], atol=1e-6)
        with self.camera(float("nan")), \
             patch.object(ha_panorama.registration, "_polynomial_prediction", return_value=None), \
             self.assertRaisesRegex(ValueError, "初配不可靠"):
            ha_panorama.coarse(self.ref, dict(path="ha"), self.pairs)

    def test_automatic_seed_uses_the_star_catalogue(self):
        with patch.object(ha_panorama.registration, "_measured_catalog", return_value=self.source), \
             patch.object(ha_panorama.stitch_meteor, "prepare", return_value="field"), \
             patch.object(ha_panorama.stitch_meteor, "solve",
                          return_value=(self.sphere, dict(stars=20))) as solve:
            model, metrics, seeds = ha_panorama.coarse(self.ref, dict(path="ha"))
        self.assertEqual((model["chart"], metrics), ("chart", dict(stars=20)))
        self.assertIs(seeds, self.source)
        self.assertEqual(solve.call_args.args[1], "field")

    def test_narrow_field_is_seeded_from_common_stars_on_the_preview(self):
        half = len(self.source) // 2
        matched = (None, None, self.source[:half], self.source[:half] + 1, self.source[half:],
                   self.source[half:] + 1, None)
        with patch.object(ha_panorama.registration, "_measured_catalog", return_value=self.source), \
             patch.object(ha_panorama.stitch_meteor, "prepare", side_effect=ValueError("narrow")), \
             patch.object(ha_panorama.registration, "prepare_target", return_value="target"), \
             patch.object(ha_panorama.registration, "_match_stars", return_value=matched), \
             patch.object(ha_panorama.target_sky, "coordinates", return_value=(10., np.array([1., 1.]))), \
             self.camera(.5) as fit:
            model, _, _ = ha_panorama.coarse(self.ref, dict(path="ha"))
        self.assertEqual(model["kind"], "sphere")
        np.testing.assert_allclose(fit.call_args.args[1], (self.source + 1) * 10 + 1)
        self.assertEqual(fit.call_args.kwargs["holdout"].tolist(), [False] * half + [True] * half)

    def test_prediction_and_manual_fine_tuning_use_native_pixels(self):
        model = dict(camera="c", pitch=2., offset=[3., 4.], correction=None)
        with patch.object(ha_panorama.stitch_meteor, "forward",
                          side_effect=lambda points, camera: points * 2 + [3, 4]) as forward, \
             patch.object(ha_panorama.ha_local_warp, "fit_local_warp", return_value="warp") as fit:
            np.testing.assert_allclose(ha_panorama.predict(model, self.source), self.source)
            self.assertNotIn("correction", forward.call_args.args[1])
            self.assertEqual(ha_panorama.manual_fine(self.ref, dict(path="ha"), model, self.pairs), "warp")
            np.testing.assert_allclose(fit.call_args.args[0](self.source), self.source)
        train, held = fit.call_args.args[3], fit.call_args.args[5]
        self.assertEqual(len(train) + len(held), len(self.pairs))
        self.assertTrue(len(held))


class RefineTest(Folder):
    def test_native_star_neighbourhoods_recover_the_true_offset(self):
        stars = star_field()
        source = self.root / "ha.tif"
        tifffile.imwrite(source, stars)
        shift = np.array([7., -4.])
        target = np.roll(stars, (-4, 7), (0, 1))
        patches = []

        class Canvas:
            native = (900, 900)
            cancelled = staticmethod(lambda: False)

            def check(self):
                pass

            def patch(self, box):
                left, top, right, bottom = box
                patches.append(box)
                gray = target[top:bottom, left:right]
                return np.dstack([gray] * 3 + [np.full_like(gray, 65535)])

        # The seed model is off by the shift; only original pixels can show it.
        with patch.object(ha_panorama, "predict", side_effect=lambda model, xy: np.asarray(xy) + shift + [1, 1]), \
             patch.object(ha_panorama.ha_local_warp, "fit_local_warp", return_value="warp") as fit:
            seeds = np.array([[0., 0.]])
            self.assertEqual(ha_panorama.refine(Canvas(), dict(path=str(source)), {}, seeds), "warp")
        _, size, native, train_a, train_b, held_a, held_b, limit, _ = fit.call_args.args
        self.assertEqual((size, native, limit), ((900, 900), (900, 900), 3.))
        self.assertTrue(patches)
        found = np.asarray(train_a + held_a), np.asarray(train_b + held_b)
        self.assertGreater(len(found[0]), 16)
        self.assertTrue(held_a)
        np.testing.assert_allclose(np.median(found[1] - found[0], axis=0), shift, atol=.3)

    def test_too_few_stars_asks_for_manual_points(self):
        source = self.root / "ha.tif"
        tifffile.imwrite(source, np.zeros((500, 500), np.uint16))
        ref = type("Ref", (), dict(native=(500, 500), cancelled=lambda self: False, check=lambda self: None))()
        with self.assertRaisesRegex(ValueError, "独立星点不足"):
            ha_panorama.refine(ref, dict(path=str(source)), {}, np.zeros((1, 2)))


class DeliveryTest(Folder):
    def ref(self, picture):
        seams = Seams(picture)
        return type("Ref", (), dict(
            paths=[], composition=b"", native=(picture.shape[1], picture.shape[0]), cancelled=lambda self: False,
            check=lambda self: None, renderer=lambda self, size: seams.renderer(b"", size, [])))(), seams

    def test_base_is_rendered_tile_by_tile_into_the_delivery_file(self):
        picture = np.random.default_rng(0).integers(0, 65535, (40, 1500, 4)).astype(np.uint16)
        picture[..., 3] = 65535
        ref, seams = self.ref(picture)
        steps = []
        dest = self.root / "base.tif"
        with patch.object(ha_panorama.desktop_stitch, "_input_details", return_value=(None, ICC)):
            ha_panorama.render_base(ref, (1500, 40), self.root, dest, lambda *args: steps.append(args))
            self.assertEqual(seams.boxes, [(0, 0, 1024, 40), (1024, 0, 1500, 40)])
            np.testing.assert_array_equal(tifffile.imread(dest), picture)
            self.assertTrue(steps)
            usage = namedtuple("usage", "total used free")(1, 1, 10)
            with patch("shutil.disk_usage", return_value=usage), \
                 self.assertRaisesRegex(ValueError, "空间不足"):
                ha_panorama.render_base(ref, (1500, 40), self.root, self.root / "no.tif", steps.append)
        self.assertFalse((self.root / "no.tif").exists())

    def test_detail_view_paints_the_frozen_recipe_in_overlapping_tiles(self):
        source = Ref(self.root)
        recipe = source.recipe()
        picture = np.full((64, 96, 4), 10000, np.uint16)
        picture[..., 3] = 65535
        seams = Seams(picture)
        ref = type("Ref", (), dict(composition=b"pto", native=(96, 64), paths=[Path("a")],
                                   renderer=lambda self, size: seams.renderer(b"", size, [])))()
        detail = ha_panorama.DetailSource(ref, recipe)
        self.assertEqual(detail.context, (b"pto", (96, 64), (Path("a"),)))
        self.assertTrue(detail.current())
        with patch.object(ha_panorama.target_sky, "coordinates", return_value=(1., np.array([0., 0.]))), \
             patch.object(ha_panorama.desktop_stitch, "_input_details", return_value=(None, None)), \
             patch("meteor_align.display_color.display_pixels", side_effect=lambda pixels, *a: (pixels >> 8).astype(np.uint8)), \
             patch.object(partitioned_panorama, "CORE", 38):
            renderer = detail.renderer(b"pto", (96, 64), None)
            whole = renderer.render(self.root, (0, 0, 96, 64), lambda: False)
            box, pixels = renderer.render(self.root, (10, 10, 20, 20), lambda: False, include_margin=True)
        self.assertEqual(whole.shape, (64, 96, 4))
        self.assertTrue((whole[8:-8, 8:-8, 0] > whole[8:-8, 8:-8, 1]).all())
        self.assertEqual(box, (10, 10, 20, 20))
        np.testing.assert_array_equal(pixels, whole[10:20, 10:20])
        Path(recipe["layers"][0]["source"][0]).write_bytes(b"changed")
        self.assertFalse(detail.current())


if __name__ == "__main__":
    unittest.main()
