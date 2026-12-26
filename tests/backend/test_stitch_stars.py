"""Star identification and lens fit for an adopted panorama, against a known camera."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile
from PIL import ImageCms
from scipy.spatial.transform import Rotation

from meteor_align import stitch_stars as ss
from meteor_align.catalog_solver import vectors

ICC = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()


def radec(rays):
    return np.column_stack((np.degrees(np.arctan2(rays[:, 1], rays[:, 0])),
                            np.degrees(np.arcsin(np.clip(rays[:, 2], -1, 1)))))


class Engine:
    """Blind identification of the first tangent window, which looks along +Z."""
    scale = 500 / np.tan(np.deg2rad(13))

    def __init__(self, truth, reserved_every=4, answer=True):
        self.truth, self.answer, self.calls = truth, answer, []
        self.reserved_every = reserved_every
        self.table = []
        self.ids = []

    def solve_from_centroids(self, sample, shape, **options):
        self.calls.append(len(sample))
        if not self.answer:
            return dict(RA=None)
        xy = np.asarray(sample)[:, ::-1]
        rays = np.column_stack(((xy - 500) / self.scale, np.ones(len(xy))))
        rays /= np.linalg.norm(rays, axis=1)[:, None]
        world = rays @ self.truth
        self.star_table = np.column_stack((radec(world), world, np.full(len(world), 3.)))
        # The first answer includes a few validation stars (ID divisible by four).
        number = np.arange(len(world)) * 4 + 1
        if len(self.calls) == 1 and self.reserved_every:
            number[::self.reserved_every] -= 1
        self.star_catalog_IDs = number
        return dict(RA=0, matched_stars=radec(world), matched_centroids=sample)


def cap_rays(count, half_angle=10, seed=0):
    rng = np.random.default_rng(seed)
    xy = rng.uniform(-1, 1, (count, 2)) * np.tan(np.deg2rad(half_angle))
    rays = np.column_stack((xy, np.ones(count)))
    return rays / np.linalg.norm(rays, axis=1)[:, None]


class IdentifyTest(unittest.TestCase):
    truth = Rotation.from_rotvec([.3, -.2, .9]).as_matrix()

    def test_validation_stars_are_removed_and_the_rotation_resolved_again(self):
        engine = Engine(self.truth)
        rays = cap_rays(30)
        with patch.object(ss, 'engine', return_value=engine):
            index, world, rotation = ss.identify(rays, lambda: False)
        np.testing.assert_allclose(rotation, self.truth, atol=1e-6)
        np.testing.assert_allclose(world, rays[index] @ self.truth, atol=1e-9)
        self.assertEqual(engine.calls, [30, 22])

    def test_unidentifiable_field_is_refused_and_cancel_wins(self):
        with patch.object(ss, 'engine', return_value=Engine(self.truth, answer=False)):
            with self.assertRaisesRegex(ValueError, '未能可靠识别'):
                ss.identify(cap_rays(30), lambda: False)
            with self.assertRaises(InterruptedError):
                ss.identify(cap_rays(30), lambda: True)


class CameraModelTest(unittest.TestCase):
    size = np.array([1200, 800])

    def setUp(self):
        rng = np.random.default_rng(2)
        self.points = rng.uniform([50, 50], [1150, 750], (120, 2))
        self.params = np.array([0, 0, 0, .04, .01, -.02, .02, 0.])
        self.orientation = Rotation.from_rotvec([.2, .5, -.4]).as_matrix()
        self.rays = ss.camera_rays(self.points, self.size, 'rectilinear', 700, self.params) @ self.orientation

    def test_fit_recovers_focal_length_centre_and_rotation(self):
        start = Rotation.from_rotvec([.01, -.008, .006]).as_matrix() @ self.orientation
        fitted = ss.fit_camera(self.points, self.rays, self.size, 'rectilinear', 700, start)
        projected = ss.camera_rays(self.points, self.size, 'rectilinear', 700, fitted) \
            @ start @ Rotation.from_rotvec(fitted[:3]).as_matrix()
        self.assertLess(np.rad2deg(np.linalg.norm(projected - self.rays, axis=1).max()), .02)
        self.assertTrue(ss.monotone(self.points, self.size, 'rectilinear', 700, fitted))
        self.assertFalse(ss.monotone(self.points, self.size, 'equidistant', 700,
                                     np.array([0, 0, 0, 0, 0, 0, -.7, -.4])))

    def test_solve_photo_recovers_orientation_and_rejects_weak_input(self):
        table = np.column_stack((radec(self.rays), self.rays, np.full(len(self.rays), 3.)))
        ids = np.arange(len(self.rays)) + 1

        class Catalog:
            star_table = table
            star_catalog_IDs = ids
        seed = np.flatnonzero(ids % 4)[:16]
        start = Rotation.from_rotvec([.004, -.003, .002]).as_matrix() @ self.orientation
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'photo.tif'
            tifffile.imwrite(path, np.zeros((800, 1200, 3), np.uint16), photometric='rgb')
            measured = (self.points, self.size)
            found = (seed, self.rays[seed], start)
            with patch.object(ss, 'engine', return_value=Catalog), \
                 patch.object(ss, 'identify', return_value=found):
                model, points, matched = ss.solve_photo(path, lambda: False, measurements=measured)
            sky = ss.camera_rays(points, self.size, model['kind'], model['focal'], np.array(model['params'])) \
                @ np.array(model['orientation'])
            self.assertLess(np.rad2deg(np.linalg.norm(sky - self.rays, axis=1).max()), .1)
            self.assertEqual(matched.tolist(), seed.tolist())
            with patch.object(ss, 'engine', return_value=Catalog), \
                 patch.object(ss, 'identify', side_effect=ValueError('no')), \
                 self.assertRaisesRegex(ValueError, '未找到可靠的镜头'):
                ss.solve_photo(path, lambda: False, measurements=measured)
            with self.assertRaisesRegex(ValueError, '星点不足'):
                ss.solve_photo(path, lambda: False, measurements=(self.points[:5], self.size))


class PeakTest(unittest.TestCase):
    stars = [(100.5, 80), (300, 200.25), (420, 330), (60, 310)]

    def frame(self, channels):
        yy, xx = np.mgrid[0:400, 0:500]
        image = np.full((400, 500), 1000.)
        for x, y in self.stars:
            image += 30000 * np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / 4.)
        planes = [image.astype(np.uint16)] * 3
        if channels == 4:
            alpha = np.full((400, 500), 65535, np.uint16)
            alpha[:, :90] = 0
            planes.append(alpha)
        return np.dstack(planes)

    def write(self, folder, channels):
        path = Path(folder) / f'{channels}.tif'
        extra = dict(extrasamples=['unassalpha']) if channels == 4 else {}
        tifffile.imwrite(path, self.frame(channels), photometric='rgb', iccprofile=ICC, **extra)
        return path

    def assert_found(self, points, expected):
        for star in expected:
            self.assertLess(np.linalg.norm(points - star, axis=1).min(), .6, star)

    def test_centroids_are_measured_in_original_pixels_within_coverage(self):
        with tempfile.TemporaryDirectory() as temp:
            points, size = ss.peaks(self.write(temp, 3))
            self.assertEqual(size.tolist(), [500, 400])
            self.assert_found(points, self.stars)
            covered, _ = ss.peaks(self.write(temp, 4))
            self.assert_found(covered, [s for s in self.stars if s[0] > 90])
            self.assertGreater(covered[:, 0].min(), 90)
            upper, _ = ss.peaks(self.write(temp, 3), upper=True)
            self.assertLess(upper[:, 1].max(), 400 * .65)
            disk, _ = ss.peaks(self.write(temp, 3), sky_disk=(.6, .5, .1))
            self.assert_found(disk, [(300, 200.25)])
            self.assertLess(np.linalg.norm(disk - [300, 200], axis=1).max(), 52)

    def test_external_panorama_peaks_are_unique_and_limited(self):
        with tempfile.TemporaryDirectory() as temp:
            path = self.write(temp, 4)
            points, size = ss.external_peaks(path, lambda: False)
            self.assertEqual(size.tolist(), [500, 400])
            self.assert_found(points, [s for s in self.stars if s[0] > 90])
            self.assertGreater(points[:, 0].min(), 90)
            self.assertEqual(len(ss.external_peaks(path, lambda: False, limit=2)[0]), 2)
            with self.assertRaises(InterruptedError):
                ss.external_peaks(path, lambda: True)


if __name__ == '__main__':
    unittest.main()
