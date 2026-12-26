"""A celestial model is bound to the exact image it was fitted on, and checked both ways."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from meteor_align import astrometry, relative_lens, relative_panorama
from meteor_align.project import signature


class FakeModel:
    """A linear 'sky' so the round trip is exact unless a test breaks it."""
    def __init__(self, size=(40, 30), profile_size=None, known=True, drift=0., covered=True, projection='rectilinear'):
        self.image_width_px, self.image_height_px = size
        width, height = profile_size or size
        self.camera_calibration_profile = SimpleNamespace(image_width_px=width, image_height_px=height,
                                                          uses_known_projection=known, base_projection_type=projection)
        self.frame_local_residual = SimpleNamespace(enabled=False)
        self.drift, self.covered = drift, covered

    def pixel_to_sky_points(self, points):
        sky = np.asarray(points, float) / 10
        return sky if self.covered else sky * np.nan

    def sky_to_pixel_points(self, sky):
        return np.asarray(sky) * 10 + self.drift


PAYLOAD = dict(image_geometry=dict(pixel_convention='0-based_pixel_center'))


class ModelTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.image = self.root / 'a.tif'
        tifffile.imwrite(self.image, np.zeros((30, 40, 3), np.uint16), photometric='rgb')
        self.json = self.root / 'a.json'
        self.json.write_text(json.dumps(PAYLOAD), 'utf-8')
        self.model = FakeModel()
        target = patch.object(astrometry, 'model_class',
                              return_value=SimpleNamespace(from_json_payload=lambda payload: self.model))
        target.start()
        self.addCleanup(target.stop)

    def test_inspection_reports_the_round_trip_and_binds_the_image(self):
        record = astrometry.inspect_model(self.json, self.image)
        self.assertEqual(record['report']['size'], [40, 30])
        self.assertEqual(record['report']['roundtrip_max_px'], 0)
        self.assertTrue(astrometry.model_current(record, self.image))
        self.assertIs(astrometry.bound_model(record, self.image), self.model)
        self.assertFalse(astrometry.model_current(record, self.root / 'gone.tif'))
        tifffile.imwrite(self.image, np.zeros((30, 41, 3), np.uint16), photometric='rgb')
        with self.assertRaisesRegex(ValueError, '输入已变化'):
            astrometry.bound_model(record, self.image)

    def test_unusable_models_are_refused(self):
        with self.assertRaisesRegex(ValueError, '像素坐标约定'):
            astrometry.parse_model({})
        for model, message in ((FakeModel(profile_size=(1, 1)), '尺寸不一致'), (FakeModel(known=False), '解析投影'),
                               (FakeModel((41, 30)), '尺寸与当前'), (FakeModel(covered=False), '覆盖不足'),
                               (FakeModel(drift=5.), '往返误差')):
            self.model = model
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                astrometry.inspect_model(self.json, self.image)

    def test_panorama_records_use_their_canvas(self):
        record = dict(kind='native_panorama_v1', image_signature=signature(self.image), payload=dict(frame='ICRS'))
        with patch('meteor_align.panorama_target.canvas_from_payload', return_value='canvas'):
            self.assertEqual(astrometry.bound_model(record, self.image), 'canvas')
        record['payload']['frame'] = 'other'
        with self.assertRaisesRegex(ValueError, 'ICRS'):
            astrometry.bound_model(record, self.image)
        record['kind'] = 'relative_panorama_target_v1'
        with self.assertRaisesRegex(ValueError, '尚未接入'):
            astrometry.bound_model(record, self.image)

    def test_sky_mapping_runs_both_ways_with_the_crop_offset(self):
        record = dict(image_signature=signature(self.image), payload=PAYLOAD)
        project = dict(reference=str(self.image), reference_astrometry=record)
        mapping = astrometry.mapping_factory(project)(dict(path=str(self.image), astrometry=record)).with_offset(2, 3)
        points = np.random.default_rng(0).uniform(0, 20, (5000, 2))
        np.testing.assert_allclose(mapping.forward(points), points + [2, 3])
        np.testing.assert_allclose(mapping.inverse(mapping.forward(points)), points)
        boundary = np.array([[5., 6.], [20., 25.]])
        self.assertEqual(mapping.target_bounds(boundary, (100, 100)), (0, 0, 29, 34))
        self.assertEqual(mapping.target_bounds(np.full((2, 2), np.nan), (100, 100)), (0, 0, 100, 100))
        self.assertEqual(astrometry.SkyMapping(object(), object()).target_bounds(boundary, (9, 9)), (0, 0, 9, 9))
        other = SimpleNamespace(coordinate_frame='relative')
        with self.assertRaisesRegex(ValueError, '坐标系不一致'):
            astrometry.SkyMapping(self.model, other)


class RelativeGeometryTest(unittest.TestCase):
    """Older relative-geometry projects keep a spherical model per source."""
    def test_stored_relative_pose_round_trips(self):
        frame = relative_panorama.frame_id('anchor', [1, 2])
        self.assertTrue(relative_panorama.canvas_frame_name(frame))
        self.assertFalse(relative_panorama.canvas_frame_name(frame[:-1]))
        ground = dict(coordinate_frame=frame, source_size=[400, 300], intrinsics=[300., 199.5, 149.5],
                      sky_poses=dict(a=np.eye(3).tolist()))
        with patch.object(relative_panorama, 'source_rays',
                          side_effect=lambda p, g, lens: np.c_[(p - [199.5, 149.5]) / 300, np.ones(len(p))]
                          / np.linalg.norm(np.c_[(p - [199.5, 149.5]) / 300, np.ones(len(p))], axis=1)[:, None]), \
             patch.object(relative_panorama, 'pixels', side_effect=lambda v, g, lens: v[:, :2] / v[:, 2:] * 300
                          + [199.5, 149.5]):
            model = relative_panorama.sky_model(dict(id='a'), ground)
            points = np.array([[10., 20], [390, 280]])
            np.testing.assert_allclose(model.sky_to_pixel_points(model.pixel_to_sky_points(points)), points, atol=1e-6)
        with self.assertRaisesRegex(ValueError, '坐标系不一致'):
            relative_panorama.sky_model(dict(id='a'), ground, canvas=SimpleNamespace())

    def test_radial_and_polynomial_lenses_invert(self):
        points = np.random.default_rng(0).uniform(0, 400, (50, 2))
        radial = dict(kind='radial_inverse_v1', center=[200, 200], span=400., k=.08)
        smooth = dict(center=[200, 200], span=400., shift=[1., -1.],
                      coefficients=(np.random.default_rng(1).uniform(-.5, .5,
                                    (relative_lens._basis(np.zeros((1, 2))).shape[1], 2))).tolist())
        for lens in (radial, smooth):
            np.testing.assert_allclose(relative_lens.warp(relative_lens.unwarp(points, lens), lens), points, atol=1e-3)
        self.assertEqual(len(relative_lens.sample_grid((400, 300), 5)), 25)


if __name__ == '__main__':
    unittest.main()
