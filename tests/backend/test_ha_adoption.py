"""The adopted Hα layer is only reused while it still matches the project."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import tifffile
from PIL import ImageCms

from meteor_align import ha_adoption
from meteor_align.ha_preview_cache import PreviewCache
from meteor_align.project import signature


class AdoptionTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.image, self.plane = self.root / 'base.tif', self.root / 'gain.tif'
        icc = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
        tifffile.imwrite(self.image, np.full((16, 24, 3), 1000, np.uint16), photometric='rgb', iccprofile=icc)
        gain = np.zeros((16, 24), np.uint16)
        gain[:, :12] = 65535
        tifffile.imwrite(self.plane, gain)
        self.record = dict(image=str(self.image), image_signature=signature(self.image), size=[24, 16])
        self.effect = dict(plane=signature(self.plane), size=[24, 16], grid=[1, [0, 0]],
                           reference=ha_adoption.reference_binding(self.record))

    def project(self, effect=None, **record):
        return dict(reference=str(self.image), meteorcraft_ui=dict(
            selected_reference=dict(self.record, **record), ha_adoption=effect or self.effect))

    def test_effect_is_active_only_for_the_adopted_reference(self):
        self.assertIs(ha_adoption.active_effect(self.project()), self.effect)
        self.assertIsNone(ha_adoption.active_effect(self.project(size=[1, 1])))
        self.assertIsNone(ha_adoption.active_effect({}))
        self.plane.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, '发生变化'):
            ha_adoption.active_effect(self.project())

    def test_recipe_must_match_base_seams_and_sky_mask(self):
        recipe = dict(kind='panorama_recipe_v1', reference=self.effect['reference'],
                      panorama=dict(self.record, preview_ownership='seams'), sky_mask=dict(digest='a'))
        for effect, record, mask, message in (
                (dict(recipe, panorama={}), {}, 'a', '配方'),
                (recipe, dict(preview_ownership='other'), 'a', '接缝'),
                (recipe, {}, 'b', '遮罩')):
            project = self.project(effect, **record)
            project['meteorcraft_ui']['target_sky_mask'] = dict(digest=mask)
            with self.assertRaisesRegex(ValueError, message):
                ha_adoption.active_effect(project)

    def test_preview_is_enhanced_on_the_celestial_grid(self):
        pixels = np.full((16, 24, 3), 1000, np.uint16)
        self.assertIs(ha_adoption.enhance_reference_preview(pixels, {}, lambda: False), pixels)
        result = ha_adoption.enhance_reference_preview(pixels, self.project(), lambda: False)
        self.assertEqual((result[0, 0, 0], result[0, 20, 0], result[0, 0, 1]), (65535, 1000, 1000))
        with self.assertRaises(InterruptedError):
            ha_adoption.enhance_reference_preview(pixels, self.project(), lambda: True)
        with self.assertRaisesRegex(ValueError, '尺寸或位深'):
            ha_adoption.enhanced(pixels, dict(self.effect, size=[2, 2]), (0, 0, 24, 16))
        shown = ha_adoption.base_preview(self.record, self.effect, lambda: False)
        self.assertGreater(int(shown[0, 0, 0]), int(shown[0, 20, 0]))
        with patch('meteor_align.external_tiff.preview_rgba',
                   return_value=np.full((16, 24, 4), 65535, np.uint16)):
            external = ha_adoption.base_preview(dict(self.record, flavor='external'), None, lambda: False)
        self.assertEqual(external.shape[:2], (16, 24))


class AdoptedRecipeTest(unittest.TestCase):
    def test_a_current_recipe_stays_active_and_paints_from_its_own_sources(self):
        with TemporaryDirectory() as temp:
            from test_ha_recipe import Ref
            ref = Ref(temp)
            ref.record['stitch_geometry'] = dict(ref.record['stitch_geometry'])
            recipe = ref.recipe()
            effect = dict(recipe, reference=ha_adoption.reference_binding(recipe['panorama']))
            project = dict(reference=ref.record['image'], meteorcraft_ui=dict(
                selected_reference=ref.record, ha_adoption=effect))
            self.assertIs(ha_adoption.active_effect(project), effect)
            self.assertEqual(len(ha_adoption.effect_inputs(effect)), 4)
            base = np.full((64, 96, 3), 10000, np.uint16)
            painted = ha_adoption.enhanced(base, effect, (0, 0, 96, 64), effect['grid'])
            self.assertGreater(int(painted[30, 40, 0]), 10000)
            self.assertIs(ha_adoption.enhanced(base, None, None), base)


class PreviewCacheTest(unittest.TestCase):
    def test_oldest_entries_leave_when_bytes_run_out(self):
        cache = PreviewCache(max_bytes=100)
        built = []

        def build(key, size=60):
            built.append(key)
            return np.zeros(size, np.uint8)
        cache.get('a', lambda: build('a'))
        cache.get('a', lambda: build('a'))
        cache.get('b', lambda: build('b'))
        cache.get('a', lambda: build('a'))
        cache.get('huge', lambda: build('huge', 500))
        cache.get('huge', lambda: build('huge', 500))
        self.assertEqual(built, ['a', 'b', 'a', 'huge', 'huge'])


if __name__ == '__main__':
    unittest.main()
