import copy
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from meteor_align import wide_profile


class OpticsTests(unittest.TestCase):
    def identity(self, path, top, exif, metadata):
        class Headers(dict):
            def get_ifd(self, code):
                return exif

        image = SimpleNamespace(getexif=lambda: Headers(top), size=(8, 6))
        with patch.object(wide_profile.Image, 'open', return_value=nullcontext(image)):
            return wide_profile.optical_identity(path, metadata)

    def test_identity_needs_camera_lens_and_processing(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'a.tif'
            tifffile.imwrite(path, np.zeros((6, 8, 3), np.uint16), photometric='rgb', iccprofile=b'icc')
            top = {271: 'Sony', 272: 'A7', 305: 'Lightroom'}
            exif = {42036: 'FE 14', 37386: 14, 41989: 14, 33437: 1.8}
            first = self.identity(path, top, exif, {})
            self.assertEqual(b'icc', first[2])
            other = self.identity(path, top, exif, dict(source_bits=14))
            self.assertNotEqual(first[1], other[1])
            for missing_top, missing_exif in (({271: 'Sony'}, exif), (top, {}), ({272: 'A7'}, exif)):
                with self.subTest(top=missing_top), self.assertRaises(ValueError):
                    self.identity(path, missing_top, missing_exif, {})

    def test_profiles_must_match_in_optics_processing_and_colour(self):
        base = ('a', ('p',), b'icc')
        self.assertTrue(wide_profile.compatible_optics(base, ('a', ('p',), b'icc')))
        for other in (('b', ('p',), b'icc'), ('a', ('q',), b'icc'), ('a', ('p',), b'other')):
            with self.subTest(other=other):
                self.assertFalse(wide_profile.compatible_optics(base, other))


class FootprintTests(unittest.TestCase):
    def setUp(self):
        pairs = [dict(hip=4 * i + 1, heldout=False, pixel=[x, y]) for i, (x, y) in
                 enumerate((x, y) for x in np.linspace(10, 90, 6).tolist()
                           for y in np.linspace(10, 90, 6).tolist())]
        self.record = dict(payload=dict(fit_metadata=dict(solver='wide_catalog_v1'), fit_pairs=pairs),
                           validation=dict(p95_px=1, max_px=3, heldout=20, fit=36,
                                           edge_expected_quadrants=[0, 1, 2, 3], edge_holdout_quadrants=[3] * 4))
        self.item = dict(path='a.tif', content_role='sky')

    def footprint(self, change=lambda item, record: None, projection='rectilinear'):
        item, record = dict(self.item), copy.deepcopy(self.record)
        change(item, record)
        model = SimpleNamespace(camera_calibration_profile=SimpleNamespace(base_projection_type=projection),
                                image_width_px=100, image_height_px=100)
        with patch.object(wide_profile, 'bound_model', return_value=model):
            return wide_profile.training_footprint(item, record)

    def test_full_frame_catalogue_solution_has_the_area_of_its_stars(self):
        self.assertAlmostEqual(.64, self.footprint(), places=5)

    def test_anything_less_than_a_full_validated_sky_solution_is_ignored(self):
        def validation(**values):
            return lambda item, record: record['validation'].update(values)

        def first_pair(**values):
            return lambda item, record: record['payload']['fit_pairs'][0].update(values)

        changes = dict(
            ground=lambda item, record: item.update(content_role='mixed'),
            regional=lambda item, record: record.update(sky_region=[1]),
            unvalidated=lambda item, record: record.pop('validation'),
            loose=validation(p95_px=4),
            partial_edges=validation(edge_expected_quadrants=[0, 1]),
            imported=lambda item, record: record.update(payload=None),
            no_pairs=lambda item, record: record['payload'].update(fit_pairs=None),
            reserved_star=first_pair(hip=4),
            off_frame=first_pair(pixel=[500, 5]),
            count=validation(fit=35),
        )
        for name, change in changes.items():
            with self.subTest(name):
                self.assertIsNone(self.footprint(change))
        self.assertIsNone(self.footprint(projection='fisheye'))


if __name__ == '__main__':
    unittest.main()
