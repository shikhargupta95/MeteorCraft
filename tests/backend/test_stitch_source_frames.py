"""A meteor photo is placed through the stitched original that saw the same sky, not one panorama orientation."""
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from meteor_align import stitch_meteor as sm

CHART = dict(kind=2, center=[799.5, 399.5], scale=1600 / (2 * np.pi), size=[1600, 800])
SIZE, FOCAL = np.array([4000, 3000]), 2400.
POSE = Rotation.from_euler('xyz', [70, 10, 25], degrees=True).as_matrix()  # the camera
SKY = Rotation.from_euler('xyz', [-20, 35, 5], degrees=True).as_matrix()  # the panorama around this original


class SourceFrameTests(unittest.TestCase):
    def setUp(self):
        catalog = sm.engine().star_table
        cam = catalog[:, 2:5].astype(float) @ POSE.T
        with np.errstate(divide='ignore', invalid='ignore'):
            points = FOCAL * cam[:, :2] / cam[:, 2:] + (SIZE - 1) / 2
        seen = np.flatnonzero((cam[:, 2] > .5) & (catalog[:, 5] < 5.5) & ((points > 0) & (points < SIZE - 1)).all(axis=1))
        self.ids, self.points = seen[:300], points[seen[:300]]
        self.canvas = sm.chart_pixels(catalog[self.ids, 2:5].astype(float) @ SKY.T, CHART)
        self.photo = dict(size=SIZE.tolist(), kind='rectilinear', focal=FOCAL, params=[0.] * 8, orientation=POSE.tolist())
        rays = sm.camera_rays(self.points, SIZE, 'rectilinear', FOCAL, np.zeros(8))
        np.testing.assert_allclose(rays @ POSE, catalog[self.ids, 2:5], atol=1e-6)

    def solve(self, frames):
        deps = [['a.pto'], *([f'frame{i}.tif'] for i in range(1 + max(frames)))]
        with patch.object(sm, 'solve_photo', return_value=(self.photo, self.points, self.ids[1:30:2])):
            return sm.solve(Path('meteor.tif'), (CHART, frames, deps), lambda: False)

    def stars(self, canvas, ids=None):
        return dict(ids=self.ids if ids is None else ids, canvas=canvas, original=self.points)

    def test_places_the_photo_with_the_original_that_shares_its_stars(self):
        elsewhere = self.stars(self.canvas + 300, ids=np.roll(self.ids, 1) * 0)
        model, metrics = self.solve({0: elsewhere, 1: self.stars(self.canvas)})
        self.assertLess(metrics['holdout_p95_px'], .5)
        np.testing.assert_allclose(sm.forward(self.points, model), self.canvas, atol=.5)
        self.assertEqual({pair['frame'] for pair in model['original_pairs']}, {'frame1.tif'})
        hip = sm.engine().star_catalog_IDs.reshape(-1)
        self.assertTrue(all(row['hip'] % 4 == 0 for row in model['holdout']))
        self.assertGreaterEqual(metrics['holdout_stars'], 5)
        self.assertTrue(set(model['seed_hip']) >= set(hip[self.ids[1:30:2]].tolist()))

    def test_refuses_when_the_independent_stars_are_not_where_the_original_put_them(self):
        hip = sm.engine().star_catalog_IDs.reshape(-1)
        canvas = self.canvas.copy()
        canvas[hip[self.ids] % 4 == 0] += 20
        with self.assertRaises(ValueError):
            self.solve({0: self.stars(canvas)})


if __name__ == '__main__':
    unittest.main()
