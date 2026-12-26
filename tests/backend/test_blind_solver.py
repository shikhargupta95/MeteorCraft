"""The offline search only proposes a seed: it is mapped back to original pixels, or refused."""
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

from meteor_align import blind_solver
from meteor_align import catalog_solver as cs

CENTER = [100., 20.]


class Solver:
    sky_mask = None

    def __init__(self, focal=75):
        self.settings = dict(focal_mm=focal, sensor_width_mm=36)
        self.messages = []

    def progress(self, text):
        self.messages.append(text)

    def check_cancel(self):
        pass


def sky(points, size, focal_px):
    """[ra, dec] seen at each pixel of a pinhole camera looking at CENTER."""
    forward, east, north = cs.basis(*CENTER)
    offset = (np.asarray(points) - np.asarray(size) / 2) / focal_px
    v = forward + offset[:, :1] * east - offset[:, 1:] * north
    v /= np.linalg.norm(v, axis=1)[:, None]
    return np.column_stack((np.degrees(np.arctan2(v[:, 1], v[:, 0])), np.degrees(np.arcsin(v[:, 2]))))


class Tetra:
    """Identifies the first 20 centroids, reading their true sky position from the camera."""
    def __init__(self, to_sky, answers=(True,)):
        self.to_sky, self.answers, self.calls = to_sky, list(answers), []

    def solve_from_centroids(self, sample, shape, **options):
        self.calls.append(shape)
        if not (self.answers.pop(0) if self.answers else False):
            return dict(RA=None)
        matched = np.asarray(sample)[:20]
        return dict(RA=CENTER[0], Dec=CENTER[1], matched_centroids=matched.tolist(),
                    matched_stars=self.to_sky(matched).tolist())


def star_frame(points, size=(900, 600)):
    image = np.full((size[1], size[0]), 800., np.float32)
    image += np.random.default_rng(0).normal(0, 5, image.shape)
    gy, gx = np.mgrid[-4:5, -4:5]
    for x, y in points:
        image[y - 4:y + 5, x - 4:x + 5] += 20000 * np.exp(-(gx ** 2 + gy ** 2) / 3.)
    return np.dstack([image.clip(0, 65535).astype(np.uint16)] * 3)


class NarrowLocateTest(unittest.TestCase):
    focal_px = 900 * 75 / 36  # 27 degrees across, so the 24 degree centre crop is used

    def setUp(self):
        self.points = np.array([(x, y) for x in range(120, 800, 90) for y in range(60, 560, 90)])
        self.points[:, 0] += self.points[:, 1] // 30
        self.image = star_frame(self.points)
        crop = int(2 * self.focal_px * np.tan(np.deg2rad(12)))
        x0, y0 = (900 - min(900, crop)) / 2, (600 - min(600, crop)) / 2
        self.crop = (min(600, min(900, crop)), min(900, crop))

        def to_sky(sample):  # tetra3 centroids are (y, x) inside the crop
            return sky(sample[:, ::-1] + [x0, y0] + np.array(.5), (900, 600), self.focal_px)
        self.to_sky = to_sky

    def locate(self, tetra, solver=None):
        with patch.object(blind_solver, 'engine', return_value=tetra):
            return blind_solver.locate(solver or Solver(), self.image)

    def test_seed_maps_catalogue_plane_to_original_pixels(self):
        solver = Solver()
        tetra = Tetra(self.to_sky)
        center, matrix = self.locate(tetra, solver)
        self.assertEqual(center, CENTER)
        stars = sky(self.points, (900, 600), self.focal_px)
        predicted = cs.transform_points(matrix, cs.plane(stars, center))
        np.testing.assert_allclose(predicted, self.points, atol=1.5)
        self.assertEqual(tetra.calls, [self.crop])
        self.assertEqual(len(solver.messages), 2)

    def test_mirrored_answer_is_tried_and_total_failure_is_refused(self):
        width = self.crop[1]

        def mirrored(sample):
            flipped = sample.copy()
            flipped[:, 1] = width - flipped[:, 1]
            return self.to_sky(flipped)
        tetra = Tetra(mirrored, answers=(False, True))
        _, matrix = self.locate(tetra)
        self.assertEqual(len(tetra.calls), 2)
        with self.assertRaises(cs.CatalogSolveFailure) as caught:
            self.locate(Tetra(self.to_sky, answers=()))
        self.assertEqual(caught.exception.flags, ['seed_search'])

    def test_too_few_stars_or_an_unsupported_field_stop_before_the_search(self):
        tetra = Tetra(self.to_sky)
        solver = Solver()
        solver.sky_mask = np.zeros((600, 900), bool)
        solver.sky_mask[:, :80] = True
        with self.assertRaises(cs.CatalogSolveFailure) as caught:
            self.locate(tetra, solver)
        self.assertEqual(caught.exception.flags, ['insufficient_centroids'])
        with self.assertRaisesRegex(ValueError, '10–30'):
            self.locate(tetra, Solver(focal=300))
        self.assertEqual(tetra.calls, [])


class WideLocateTest(unittest.TestCase):
    size = (3000, 2000)
    focal_px = 3000 * 14 / 36

    def setUp(self):
        self.stars = np.array([[x, y] for x in range(150, 2900, 110) for y in range(150, 1900, 110)], float)
        self.windows = blind_solver._wide_windows(self.stars, self.size, self.focal_px)

    def locate(self, tetra):
        with patch.object(blind_solver, 'engine', return_value=tetra), \
             patch('meteor_align.centroids.processed_star_points', return_value=self.stars):
            return blind_solver.locate_wide(Solver(14), np.zeros((2000, 3000, 3), np.uint16))

    def test_window_match_is_returned_in_original_pixels(self):
        coordinates, original = self.windows[0]
        scale = 1000 / (2 * np.tan(np.deg2rad(12)))
        sample = coordinates[:100, ::-1] * scale + 500

        def to_sky(matched):
            index = [int(np.argmin(np.linalg.norm(sample - m, axis=1))) for m in matched]
            return sky(original[index], self.size, self.focal_px)
        center, matrix = self.locate(Tetra(to_sky))
        predicted = cs.transform_points(matrix, cs.plane(sky(original, self.size, self.focal_px), center))
        np.testing.assert_allclose(predicted, original, atol=1e-3)

    def test_every_window_and_parity_is_tried_before_giving_up(self):
        tetra = Tetra(None, answers=())
        with self.assertRaises(cs.CatalogSolveFailure) as caught:
            self.locate(tetra)
        self.assertEqual(caught.exception.flags, ['seed_search'])
        self.assertEqual(len(tetra.calls), 2 * len(self.windows))

    def test_answer_that_moved_the_centroids_is_ignored(self):
        class Moved(Tetra):
            def solve_from_centroids(self, sample, shape, **options):
                result = super().solve_from_centroids(sample, shape, **options)
                result['matched_centroids'] = (np.asarray(result['matched_centroids']) + 1).tolist()
                return result
        with self.assertRaises(cs.CatalogSolveFailure):
            self.locate(Moved(lambda m: np.zeros((len(m), 2)), answers=[True] * 40))

    def test_no_stars_fails_without_loading_the_engine(self):
        self.stars = self.stars[:3]
        with self.assertRaises(cs.CatalogSolveFailure) as caught:
            self.locate(None)
        self.assertEqual(caught.exception.flags, ['insufficient_centroids'])


class EngineTest(unittest.TestCase):
    def test_database_is_loaded_once_from_the_app_resources(self):
        loads = []
        fake = types.ModuleType('tetra3')
        fake.Tetra3 = lambda load_database: loads.append(load_database) or object()
        with patch.dict(sys.modules, tetra3=fake), patch.object(blind_solver, '_engine', None), \
             patch.object(sys, 'path', list(sys.path)):
            self.assertIs(blind_solver.engine(), blind_solver.engine())
        self.assertEqual([p.parts[-3:] for p in loads], [('resources', 'catalogs', 'tetra3-default.npz')])


if __name__ == '__main__':
    unittest.main()
