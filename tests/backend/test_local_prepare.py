from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from meteor_align import local_prepare


def model(projection='rectilinear', size=(64, 48)):
    return SimpleNamespace(camera_calibration_profile=SimpleNamespace(base_projection_type=projection),
                           image_width_px=size[0], image_height_px=size[1])


class InspectProjectTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.photo = str(self.folder / 'a.tif')
        tifffile.imwrite(self.photo, np.zeros((48, 64, 3), np.uint16), photometric='rgb')
        (self.folder / 'model.bin').write_bytes(b'1')

    def inspect(self, *items, meta=None, solved=None, segmentation=True):
        meta = dict(camera='A7', focal_mm=14, time_seconds=1) if meta is None else meta
        weights = self.folder / ('model.bin' if segmentation else 'absent.bin')
        with patch.object(local_prepare, 'MODEL', weights), \
                patch.object(local_prepare, 'frame_metadata', return_value=meta), \
                patch.object(local_prepare, 'bound_model', return_value=solved or model()):
            return local_prepare.inspect_project(dict(sources=list(items)))

    def item(self, name='a', role='sky', **extra):
        return dict(id=name, path=self.photo, content_role=role, astrometry=dict(x=1), **extra)

    def test_solved_sky_and_mixed_photos_are_ready(self):
        report = self.inspect(self.item(), self.item('b', 'mixed'), self.item('off', enabled=False))
        self.assertTrue(report['ready'], report)
        self.assertEqual(2, report['count'])

    def test_each_unusable_photo_says_why(self):
        def problems(item, **kwargs):
            report = self.inspect(item, **kwargs)
            self.assertFalse(report['ready'])
            return report['rows'][0]['problems']

        self.assertEqual(1, len(problems(self.item(role='unclassified'))))
        unsolved = dict(self.item(), astrometry=None)
        self.assertEqual(1, len(problems(unsolved)))
        failed = dict(unsolved, last_catalog_solve=dict(status='failed', reason='too few stars'))
        self.assertIn('too few stars', problems(failed)[0])
        self.assertEqual(2, len(problems(self.item(), solved=model('fisheye', (10, 10)))))
        self.assertEqual(1, len(problems(self.item(role='mixed'), meta=dict(camera='A7', focal_mm=14))))
        self.assertEqual(1, len(problems(dict(self.item(), path=str(self.folder / 'gone.tif')))))

    def test_project_wide_blockers(self):
        def issues(*items, **kwargs):
            report = self.inspect(*items, **kwargs)
            self.assertFalse(report['ready'])
            return len(report['issues'])

        self.assertEqual(1, issues())
        self.assertEqual(2, issues(self.item(role='ground')))
        self.assertEqual(1, issues(self.item(role='mixed'), segmentation=False))
        self.assertEqual(1, issues(self.item(role='mixed'), meta=dict(time_seconds=1)))
        two = iter([dict(camera='A7', focal_mm=14), dict(camera='Z6', focal_mm=14)])
        with patch.object(local_prepare, 'frame_metadata', side_effect=lambda path: next(two)), \
                patch.object(local_prepare, 'bound_model', return_value=model()):
            report = local_prepare.inspect_project(dict(sources=[self.item(), self.item('b')]))
        self.assertEqual(1, len(report['issues']))


if __name__ == '__main__':
    unittest.main()
