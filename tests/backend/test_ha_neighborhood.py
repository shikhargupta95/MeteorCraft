"""An incorrect coarse prediction must be checked against both stellar neighborhoods."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np
import tifffile
from scipy.spatial import cKDTree

from meteor_align import ha_neighborhood as n
from meteor_align.ha_neighborhood import verified_pairs


class NeighborhoodTest(unittest.TestCase):
    def test_gray_source_recovers_red_stars_outside_initial_eight_pixels(self):
        rng = np.random.default_rng(654)
        stars = np.zeros((1050, 1250), dtype=np.float32)
        positions = rng.integers([5, 5], [1045, 1245], size=(3000, 2))
        nearest = cKDTree(positions).query(positions, k=2)[0][:, 1]
        y, x = positions[nearest > 12].T
        stars[y, x] = rng.uniform(7000, 60000, len(x))
        source = cv2.GaussianBlur(stars, (7, 7), 1.2).astype(np.uint16)
        shift = np.array([14, -10])
        red = np.roll(source, shift[::-1], axis=(0, 1))
        unrelated = np.fliplr(source)
        with TemporaryDirectory() as temp:
            gray, rgb = Path(temp) / 'gray.tif', Path(temp) / 'reference.tif'
            tifffile.imwrite(gray, source)
            tifffile.imwrite(rgb, np.stack([red, unrelated, unrelated], axis=2), photometric='rgb')
            training, targets, held, checked = verified_pairs(
                gray, rgb, lambda points: points, [], lambda: False)
        self.assertGreater(len(training), 30)
        self.assertGreater(len(held), 8)
        for points, matches in ((training, targets), (held, checked)):
            np.testing.assert_allclose(matches - points, np.broadcast_to(shift, matches.shape), atol=.001)


class NeighborhoodGuardTest(unittest.TestCase):
    def test_edges_transparency_and_small_frames(self):
        image = np.zeros((100, 100, 2), np.uint16)
        image[..., 1] = 1
        image[5, 5, 1] = 0
        self.assertIsNone(n._patch(image, -1, 0, 10, 10))
        self.assertIsNone(n._patch(image, 0, 0, 10, 10))
        self.assertEqual(n._patch(image, 20, 20, 10, 10).shape, (10, 10))
        self.assertIsNone(n._centroid(image, (2, 2), 3))
        self.assertIsNone(n._centroid(image, (50, 50), 3))  # flat: nothing above the pedestal
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'small.tif'
            tifffile.imwrite(path, np.zeros((200, 200), np.uint16))
            for group in verified_pairs(path, path, lambda p: p, [], lambda: False):
                self.assertEqual(group.shape, (0, 2))

    def test_unusable_predictions_are_not_measured(self):
        flat = np.zeros((500, 500), np.float32)
        gy, gx = np.mgrid[-95:96, -95:96].astype('f')
        for center, step in (((250, 250), 20), ((250, 250), np.nan), ((5, 5), 1)):
            projected = np.array([center, np.add(center, (step, 0)), np.add(center, (0, step))], float)
            self.assertIsNone(n._verify(flat, flat, np.array([250., 250]), projected, (gx, gy)))
        huge = np.array([(1000, 1000), (1008, 1008), (992, 1008)], float)
        self.assertIsNone(n._verify(flat, np.zeros((2000, 2000)), np.array([250., 250]), huge, (gx, gy)))
        projected = np.array([(250, 250), (251, 250), (250, 251)], float)
        self.assertIsNone(n._verify(flat, flat, np.array([20., 20]), projected, (gx, gy)))

    def test_correction_needs_enough_well_spread_matches(self):
        predict = lambda p: np.asarray(p, float)
        rng = np.random.default_rng(0)
        points = rng.uniform(0, 1000, (60, 2))
        refined = n._corrected_prediction(predict, points, points + [3, -2], (1000, 1000))
        np.testing.assert_allclose(refined(points[:5]), points[:5] + [3, -2], atol=1e-6)
        self.assertIsNone(n._corrected_prediction(predict, points[:10], points[:10], (1000, 1000)))
        line = np.column_stack((points[:, 0], points[:, 0]))
        self.assertIsNone(n._corrected_prediction(predict, line, line, (1000, 1000)))


if __name__ == '__main__':
    unittest.main()
