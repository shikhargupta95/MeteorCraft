import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import ImageCms
import tifffile

from meteor_align import final_export

SQUARE = [[1, 1], [8, 1], [8, 8]]


def model(width, height, projection='rectilinear'):
    return SimpleNamespace(camera_calibration_profile=SimpleNamespace(base_projection_type=projection),
                           image_width_px=width, image_height_px=height)


class PreflightTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.icc = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
        self.photo = self.tiff('photo.tif', (32, 48))
        self.base = self.tiff('base.tif', (64, 96))

    def tiff(self, name, shape, **options):
        path = self.folder / name
        options.setdefault('iccprofile', self.icc)
        tifffile.imwrite(path, np.zeros((*shape, 3), np.uint16), photometric='rgb', **options)
        return str(path)

    def preflight(self, *items, source=None, target=None, **project):
        mapping = SimpleNamespace(source=source or model(48, 32), target=target or model(96, 64))
        project.setdefault('reference', self.base)
        with patch.object(final_export, 'mapping_factory', return_value=lambda item: mapping):
            return final_export.preflight_final(dict(project, sources=list(items)))

    def item(self, **extra):
        return dict(id='a', path=self.photo, polygons=[SQUARE], **extra)

    def test_report_describes_the_base_and_each_source(self):
        report = self.preflight(self.item(), self.item(enabled=False))
        self.assertEqual(([96, 64], [48, 32], 'srgb', 3, [dict(id='a', encoding='srgb')]),
                         tuple(report[k] for k in ('size', 'minimum_long_short', 'base_encoding',
                                                   'base_channels', 'sources')))

    def test_refusals(self):
        small = self.tiff('small.tif', (16, 24))
        cases = dict(
            nothing=dict(items=()),
            panorama=dict(reference_astrometry=dict(kind='native_panorama_v1')),
            unselected=dict(items=(dict(self.item(), polygons=[]),)),
            fisheye=dict(source=model(48, 32, 'fisheye')),
            source_size=dict(source=model(10, 10)),
            base_size=dict(target=model(10, 10)),
            upscaled=dict(reference=small, target=model(24, 16)),
        )
        for name, case in cases.items():
            items = case.pop('items', (self.item(),))
            with self.subTest(name), self.assertRaises(ValueError):
                self.preflight(*items, **case)

    def test_colour_space_must_be_recorded(self):
        adobe = self.tiff('adobe.tif', (8, 8))
        with patch.object(ImageCms, 'getProfileDescription', return_value='Adobe RGB (1998)'):
            self.assertEqual('adobe_rgb', final_export.image_info(adobe, panorama=True)[1])
            with self.assertRaises(ValueError):
                final_export.image_info(adobe)
        linear = self.tiff('linear.tif', (8, 8), iccprofile=None, metadata=None, description=json.dumps(
            dict(producer='meteor_align_local_v1', color_encoding='linear_srgb')))
        self.assertEqual('linear', final_export.image_info(linear)[1])
        for name, text in (('bare.tif', None), ('text.tif', 'holiday')):
            path = self.tiff(name, (8, 8), iccprofile=None, metadata=None, description=text)
            with self.subTest(name), self.assertRaises(ValueError):
                final_export.image_info(path)

    def test_camera_size_of_an_unreadable_raw_is_reported(self):
        raw = self.folder / 'a.arw'
        raw.write_bytes(b'not raw')
        with patch.object(final_export.raw_input, 'is_developed', return_value=False), self.assertRaises(ValueError):
            final_export.original_size(dict(path=self.photo, original_path=str(raw)))


if __name__ == '__main__':
    unittest.main()
