"""A frozen Hα recipe paints only the red channel, inside its mask, and refuses changed sources."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import tifffile
from PIL import ImageCms

from meteor_align import ha_recipe, target_sky
from meteor_align.project import signature

ICC = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
NATIVE, PREVIEW = (96, 64), (48, 32)
SETTINGS = dict(strength=100, overlap="max", protection=0, suppress_background=False)


class Ref:
    """The adopted panorama as make_recipe sees it: a half-size preview of a 96x64 canvas."""
    def __init__(self, root, ha_values=(20000,)):
        self.root = Path(root)
        self.native, self.preview = NATIVE, PREVIEW
        self.native_grid = (1., np.array([0., 0.]))
        self.composition = b"pto"
        self.base = self.root / "preview.tif"
        pixels = np.full((32, 48, 3), 10000, np.uint16)
        tifffile.imwrite(self.base, pixels, photometric="rgb", iccprofile=ICC)
        source = self.root / "source.tif"
        tifffile.imwrite(source, pixels, photometric="rgb")
        self.record = dict(flavor="desktop_stitch", image=str(self.base), size=list(PREVIEW),
                           image_signature=signature(self.base),
                           stitch_geometry={"pto": signature(source), "sources": [signature(source)]})
        self.layers = []
        for number, value in enumerate(ha_values):
            path = self.root / f"ha{number}.tif"
            tifffile.imwrite(path, np.full((64, 96), value, np.uint16))
            self.layers.append(dict(path=str(path), signature=signature(path)[1:],
                                    model=dict(kind="identity"), separation=50))

    def check(self):
        pass

    def recipe(self, **settings):
        with patch.object(target_sky, "coordinates", return_value=(2., np.array([0., 0.]))):
            return ha_recipe.make_recipe(self, self.layers, {**SETTINGS, **settings})


def paint(recipe, base=None):
    base = np.full((64, 96, 3), 10000, np.uint16) if base is None else base
    with ha_recipe.sampling(recipe, lambda: False) as sampler:
        return sampler.paint(base, (0, 0), (0, 0, 96, 64), recipe["grid"])


class HaRecipeTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.ref = Ref(self.root)

    def test_recipe_freezes_sources_and_lists_every_dependency(self):
        self.ref.layers[0]["separation"] = 250
        recipe = self.ref.recipe()
        self.assertEqual(recipe["layers"][0]["separation"], 100)
        self.assertEqual(recipe["layers"][0]["source"], signature(self.ref.layers[0]["path"]))
        self.assertEqual(len(ha_recipe.dependencies(recipe)), 4)
        custom = self.root / "mask.tif"
        tifffile.imwrite(custom, np.zeros((64, 96), np.uint8))
        self.ref.record["preview_ownership"] = signature(custom)
        self.assertEqual(len(ha_recipe.dependencies(self.ref.recipe(mask_path=str(custom)))), 6)
        with self.assertRaisesRegex(ValueError, "天空遮罩"):
            self.ref.recipe(project_mask=True)
        tifffile.imwrite(self.ref.layers[0]["path"], np.zeros((64, 95), np.uint16))
        with self.assertRaisesRegex(ValueError, "发生变化"):
            self.ref.recipe()

    def test_signal_is_added_to_red_only_and_limited_to_the_region(self):
        result = paint(self.ref.recipe(region=[10, 20, 30, 40]))
        inside = np.zeros((64, 96), bool)
        inside[20:40, 10:30] = True
        self.assertTrue((result[inside, 0] > 10000).all())
        self.assertTrue((result[~inside, 0] == 10000).all())
        self.assertTrue((result[..., 1:] == 10000).all())

    def test_mean_overlap_is_weaker_than_the_brightest_layer(self):
        ref = Ref(self.root, ha_values=(40000, 4000))
        brightest = paint(ref.recipe(overlap="max"))[32, 48, 0]
        average = paint(ref.recipe(overlap="mean"))[32, 48, 0]
        self.assertGreater(brightest, average)
        self.assertGreater(average, 10000)

    def test_custom_mask_and_its_alpha_gate_the_signal(self):
        mask = self.root / "mask.tif"
        pixels = np.zeros((64, 96, 2), np.uint16)
        pixels[:, :48, 0] = 65535
        pixels[:32, :, 1] = 65535
        tifffile.imwrite(mask, pixels, photometric="minisblack", planarconfig="contig",
                         extrasamples="unassalpha")
        result = paint(self.ref.recipe(mask_path=str(mask)))
        self.assertGreater(result[10, 10, 0], 10000)
        self.assertEqual(result[50, 10, 0], 10000)
        self.assertEqual(result[10, 80, 0], 10000)
        tifffile.imwrite(mask, np.zeros((10, 10), np.uint8))
        with self.assertRaisesRegex(ValueError, "自定义遮罩"):
            paint(self.ref.recipe(mask_path=str(mask)))

    def test_project_sky_mask_wins_over_the_custom_mask(self):
        self.ref.record["_sky_mask"] = {"reviewed": True}
        matte = np.zeros((32, 48), np.uint8)
        matte[:, :24] = 255
        recipe = self.ref.recipe(project_mask=True)
        with patch.object(target_sky, "load_mask", return_value=matte):
            result = paint(recipe)
        self.assertGreater(result[30, 10, 0], 10000)
        self.assertEqual(result[30, 80, 0], 10000)

    def test_background_suppression_balances_layers_and_keeps_alpha_in_views(self):
        rng = np.random.default_rng(0)
        ref = Ref(self.root, ha_values=(20000, 30000))
        for layer in ref.layers:
            tifffile.imwrite(layer["path"], rng.integers(5000, 9000, (64, 96)).astype(np.uint16))
            layer["signature"] = signature(layer["path"])[1:]
        pixels = np.full((32, 48, 4), 10000, np.uint16)
        pixels[..., 3] = 65535
        pixels[:, :8, 3] = 0
        tifffile.imwrite(ref.base, pixels, photometric="rgb", extrasamples="unassalpha", iccprofile=ICC)
        ref.record["image_signature"] = signature(ref.base)
        recipe = ref.recipe(suppress_background=True, protection=70)
        with ha_recipe.sampling(recipe, lambda: False) as sampler:
            self.assertIsNotNone(sampler.halos)
            self.assertTrue(all(layer.emission is not None for layer in sampler.layers))
            views = sampler.views()
        self.assertEqual({name: view.shape[:2] for name, view in views.items()},
                         dict(base=(32, 48), composite=(32, 48), emission=(32, 48)))
        self.assertEqual(views["composite"][0, 0, 3], 0)
        self.assertEqual(views["composite"][0, 20, 3], 255)

    def test_delivery_is_written_from_the_recipe_and_checks_the_canvas(self):
        base, output = self.root / "base.tif", self.root / "out.tif"
        tifffile.imwrite(base, np.full((64, 96, 3), 10000, np.uint16), photometric="rgb", iccprofile=ICC)
        recipe = self.ref.recipe()
        ha_recipe.write_rgb(base, output, recipe, NATIVE, (1., [0, 0]), self.root, 16, lambda: False)
        np.testing.assert_array_equal(tifffile.imread(output), paint(recipe))
        with self.assertRaisesRegex(ValueError, "不一致"):
            ha_recipe.write_rgb(base, output, recipe, (10, 10), None, self.root, 16, lambda: False)

    def test_a_source_changed_during_sampling_is_reported(self):
        recipe = self.ref.recipe()
        with self.assertRaisesRegex(ValueError, "变化"):
            with ha_recipe.sampling(recipe, lambda: False):
                Path(recipe["panorama"]["stitch_geometry"]["pto"][0]).write_bytes(b"changed")


if __name__ == "__main__":
    unittest.main()
