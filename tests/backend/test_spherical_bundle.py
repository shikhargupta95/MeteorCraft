"""New spherical solver: independent cameras, lens round trip, and empty overlap."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from meteor_align.relative_lens import unwarp, warp
from meteor_align.spherical_bundle import solve


class SphericalBundleTests(unittest.TestCase):
    def test_focal_radial_and_poses_from_correspondences(self):
        rng = np.random.default_rng(11)
        size = (1600, 1000)
        center = [799.5, 499.5]
        lens = dict(kind='radial_inverse_v1', center=center, span=1600, k=.12)
        world = rng.normal(size=(7000, 3))
        world[:, 2] = np.abs(world[:, 2])
        world /= np.linalg.norm(world, axis=1)[:, None]
        descriptors = rng.normal(size=(len(world), 32)).astype(np.float32)
        features, truth = {}, {}
        for n, angles in enumerate([(-16, 4), (0, 0), (17, 7), (4, -15)]):
            name = str(n)
            truth[name] = Rotation.from_euler('yx', angles, degrees=True).as_matrix()
            camera = world @ truth[name].T
            visible = camera[:, 2] > .6
            rays = camera[visible]
            ideal = center + rays[:, :2] * [715., -715.] / rays[:, 2, None]
            xy = warp(ideal, lens)
            inside = ((xy >= 0) & (xy < size)).all(axis=1)
            np.testing.assert_allclose(unwarp(xy[inside], lens), ideal[inside], atol=1e-5)
            features[name] = (xy[inside], descriptors[visible][inside], size)
        result, report = solve(features, [685., *center], size)
        self.assertIsNotNone(result)
        poses, intrinsics, k = result
        self.assertAlmostEqual(intrinsics[0], 715., places=2)
        self.assertAlmostEqual(k, .12, places=4)
        for name, pose in poses.items():
            np.testing.assert_allclose(pose, truth[name] @ truth[report['anchor']].T, atol=1e-5)
        self.assertTrue(all(row['p95_px'] < .01 for row in report['checks']))

    def test_sensor_border_round_trip_through_render_projection(self):
        from meteor_align.ground_camera import pixels, rays
        points = np.array([[0., 0.], [1599., 999.], [1599., 500.], [800., 500.]])
        for k in (-.35, .35):
            geometry = dict(intrinsics=[715., 799.5, 499.5], source_size=(1600, 1000),
                            relative_lens=dict(kind='radial_inverse_v1', center=[799.5, 499.5], span=1600, k=k))
            np.testing.assert_allclose(pixels(rays(points, geometry, 'a'), geometry, 'a'), points, atol=1e-6)
            self.assertTrue(np.isnan(pixels([[4., 0., 1.]], geometry, 'a')).all())

    def test_empty_has_no_publishable_geometry(self):
        solution, report = solve({}, [700, 799.5, 499.5], (1600, 1000))
        self.assertIsNone(solution)
        self.assertFalse(report['checks'])
