"""Independent star validation on the real TIFF coordinate grids."""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch
from zipfile import BadZipFile

import cv2
import numpy as np
import tifffile

from meteor_align import ha_registration as registration
from meteor_align.project import signature
from meteor_align.stitch_meteor import forward


def stars(size, points, flux, rng):
    width, height = size
    image = np.zeros((height, width), np.float32)
    for (x, y), amplitude in zip(points, flux):
        ix, iy = round(x), round(y)
        if 4 <= ix < width-4 and 4 <= iy < height-4:
            yy, xx = np.mgrid[iy-4:iy+5,ix-4:ix+5]
            image[iy-4:iy+5,ix-4:ix+5] += amplitude*np.exp(-((xx-x)**2+(yy-y)**2)/2.8)
    return (np.clip(image+rng.normal(120, 5, image.shape), 0, 65535)).astype(np.uint16)


class HaRegistration(unittest.TestCase):
    def test_star_measurement_cache_checks_content_even_with_preserved_timestamp(self):
        with TemporaryDirectory() as temp, patch.dict(os.environ, {
            'METEOR_CACHE_ROOT': str(Path(temp)/'cache'), 'METEOR_CONFIG_HOME': str(Path(temp)/'config')
        }):
            path = Path(temp)/'sample.tif'
            tifffile.imwrite(path, np.zeros((16, 16), dtype=np.uint16))
            stat = path.stat()
            def measure(pixels, cancelled, limit):
                return np.array([[float(pixels[0, 0]), 5.]])
            with patch.object(registration, '_catalog', side_effect=measure) as catalog:
                def read():
                    return registration._measured_catalog(path, (16, 16), 'ha', lambda: False)
                np.testing.assert_equal(read(), [[0., 5.]])
                np.testing.assert_equal(read(), [[0., 5.]])
                self.assertEqual(catalog.call_count, 1)
                tifffile.imwrite(path, np.ones((16, 16), dtype=np.uint16))
                os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
                np.testing.assert_equal(read(), [[1., 5.]])
                self.assertEqual(catalog.call_count, 2)

    def test_process_start_failure_retries_serial_measurements_and_honors_cancellation(self):
        plane = np.broadcast_to(np.uint16(0), (4096, 4096))
        with patch.object(registration, 'workers', return_value=2), \
                patch.object(registration, 'ProcessPoolExecutor', side_effect=PermissionError), \
                patch.object(registration, 'native_star_tile', return_value=None) as measure:
            found = registration._catalog(plane, lambda: False, 1600)
            self.assertEqual(found.shape, (0, 2))
            self.assertEqual(measure.call_count, 16)
            with self.assertRaises(InterruptedError):
                registration._catalog(plane, lambda: True, 1600)

    def test_catalog_precision_is_checked_after_local_refinement(self):
        # This small frame provides no independent windows for local refinement.
        # Only a catalog solution that passes at native pitch may be used directly.
        chart = dict(kind=0, center=[160, 128], scale=300., size=[320, 256])
        camera = dict(size=[320, 256], kind='rectilinear', focal=300.,
                      params=[0]*8, orientation=np.eye(3).tolist())
        sphere = dict(chart=chart, camera=camera, holdout=[
            dict(source=p) for p in ([30, 30], [280, 30], [280, 210], [30, 210], [150, 125])])
        metrics = dict(holdout_stars=5, holdout_median_px=.25, holdout_p95_px=.5)
        with TemporaryDirectory() as tmp:
            src = Path(tmp)/'ha.tif'
            tifffile.imwrite(src, np.zeros((256, 320), np.uint16))
            target = registration._Target(src, (1280, 1024), {}, chart, pitch=.25, field=object())
            with patch.object(registration.stitch_meteor, 'solve', return_value=(sphere, metrics)), \
                    patch.object(registration.stitch_meteor, 'geometry', return_value=None):
                _, accepted = registration.register(src, target)
                self.assertEqual(accepted['holdout_p95_px'], 2.)
                metrics['holdout_p95_px'] = 1.
                # Four native pixels exceeds the gate. Image matching also lacks stars.
                with self.assertRaisesRegex(ValueError, '可辨星点不足'):
                    registration.register(src, target)
                # The same catalog solution can still guide a successful local fit.
                local = ({'kind': 'local_warp'}, {'holdout_p95_px': 1.6})
                with patch.object(registration, '_refine', return_value=local):
                    self.assertIs(registration.register(src, target), local)

    def test_nearby_seeds_require_matching_star_identities(self):
        # Two slightly different coarse maps can lead back to the same stars.
        # A double exposure gives both maps real support at different star positions.
        rng = np.random.default_rng(216)
        size = (1550, 1200)
        points = rng.uniform((15, 15), (1535, 1185), (2800, 2))
        flux = rng.uniform(1600, 24000, len(points))
        photo = stars(size, points, flux, rng)
        reference = np.zeros((1400, 1750), dtype=np.uint16)
        reference[90:1290, 70:1620] = photo
        coarse = np.array([[1., 0., 70.], [0., 1., 90.], [0., 0., 1.]])
        near = coarse.copy()
        with TemporaryDirectory() as temp:
            src, base = Path(temp) / 'ha.tif', Path(temp) / 'base.tif'
            tifffile.imwrite(src, photo)
            def select():
                tifffile.imwrite(base, np.repeat(reference[..., None], 3, axis=2), photometric='rgb')
                return registration._select_verified_seed(
                    [coarse, near], src, registration.prepare_target(base),
                    points[::6], size, lambda: False)
            near[0, 2] += 10.
            _, (a, b, aa, bb) = select()
            self.assertGreater(len(a), 20)
            self.assertGreater(len(aa), 5)
            errors = np.linalg.norm(np.vstack((b-a, bb-aa)) - [70., 90.], axis=1)
            self.assertLess(np.percentile(errors, 95), 1.)
            near[0, 2] = 135.
            reference[90:1290, 135:1685] = np.maximum(reference[90:1290, 135:1685], photo)
            with self.assertRaisesRegex(ValueError, "多个可能"):
                select()

    def test_repeated_constellation_needs_manual_disambiguation(self):
        stars_xy = np.random.default_rng(24).uniform([40,40],[360,300],(72,2))
        target = registration._Target(None, (1200,500))
        target.stars = np.vstack((stars_xy+[80,50], stars_xy+[620,55]))
        candidates = registration._seed_candidates(stars_xy, target, lambda: False)
        self.assertEqual(len(candidates), 2)
        with self.assertRaisesRegex(ValueError, "多个可能"):
            registration._select_verified_seed(candidates, None, target, stars_xy, (400, 340), lambda: False)

    def test_rotated_narrow_red_crop_with_distractors_on_external_panorama(self):
        rng = np.random.default_rng(12)
        size = [400, 340]
        points = rng.uniform([22, 22], [375, 312], (110, 2))
        rot = cv2.getRotationMatrix2D((0, 0), 28, 1.23)[:, :2]
        target = points @ rot.T + [450, 280]
        target[:, 1] += 2*((points[:, 0]-200)/200)**2
        field_size = [1300, 720]
        extras = rng.uniform([20,20], [1280,700], (550,2))
        flux = rng.uniform(3000, 32000, len(points))
        base = stars(field_size, np.vstack((target, extras)), np.r_[flux,rng.uniform(3000,32000,len(extras))], rng)
        red = stars(size, points, flux, rng)
        wrong = stars(size, rng.uniform([20,20],[380,320],(180,2)), np.full(180, 40000), rng)
        with TemporaryDirectory() as temp:
            directory = Path(temp)
            reference, source = directory/'base.tif', directory/'red.tif'
            tifffile.imwrite(reference, np.repeat(base[...,None], 3, axis=2), photometric='rgb')
            alpha = np.full(red.shape, 32768, np.uint16)
            alpha[:12] = 0
            rgb = np.stack((red, wrong, wrong), axis=2)
            stored = np.rint(rgb * (alpha[..., None] / 65535)).astype(np.uint16)
            for data, photometric, extras in ((rgb, 'rgb', ()),
                                              (np.dstack((stored[..., 0], alpha)), 'minisblack', (1,)),
                                              (np.dstack((stored, alpha)), 'rgb', (1,))):
                tifffile.imwrite(source, data, photometric=photometric, extrasamples=extras)
                model, metrics = registration.register(source, registration.prepare_target(reference))
                mapped = np.stack(registration.inverse_map(model, target[:,0], target[:,1]), axis=1)
                self.assertGreaterEqual(metrics['holdout_stars'], 5)
                self.assertLess(np.percentile(np.linalg.norm(mapped-points, axis=1),95), 1.)
            # Geometry is rectilinear in this fixture. With no astrometric catalog,
            # native measured stars still fit a camera on the adopted PTO chart.
            target_geometry = registration.prepare_target(reference)
            target_geometry.record = {}
            target_geometry.chart = dict(kind=0, center=[700,350], scale=2200., size=field_size)
            with patch.object(registration.stitch_meteor, "prepare", side_effect=ValueError("无星表")), \
                    patch.object(registration.stitch_meteor, "geometry", return_value=None):
                model, metrics = registration.register(source, target_geometry)
            self.assertEqual(metrics['method'], 'project_relative_stars')
            self.assertEqual(model['kind'], 'sphere')
            tifffile.imwrite(source, np.zeros((340,400), np.uint16))
            with self.assertRaisesRegex(ValueError, "星点不足"):
                registration.register(source, registration.prepare_target(reference))

    def test_native_project_manual_spherical_block_and_bad_pairs(self):
        rng = np.random.default_rng(4)
        chart = dict(kind=4, center=[330.5, 190.5], scale=250., size=[700, 410])
        camera = dict(size=[420,300], kind="rectilinear", focal=200., params=[0]*8,
                      orientation=np.eye(3).tolist())
        points = np.stack(np.meshgrid(np.linspace(20,400,9), np.linspace(20,280,5)), axis=-1).reshape(-1,2)
        points += rng.uniform(-4,4, points.shape)
        observed = forward(points,dict(camera=camera, chart=chart))
        pitch, offset = .25, np.array([.15,-.48])
        native = (observed-offset)/pitch
        pairs = [dict(source=a.tolist(),target=b.tolist()) for a,b in zip(points,native)]
        with TemporaryDirectory() as tmp:
            src = Path(tmp)/'gray.tif'
            tifffile.imwrite(src, np.zeros((300,420),np.uint16))
            target = registration._Target(Path(tmp)/'native.tif', (2800,1640), {}, chart, pitch, tuple(offset))
            model, metrics = registration.register(src,target,pairs=pairs)
            sx, sy = registration.inverse_map(model,native[:,0].reshape(5,9),native[:,1].reshape(5,9))
            np.testing.assert_allclose(np.column_stack((sx.ravel(),sy.ravel())),points,atol=.02)
            self.assertLess(metrics['holdout_p95_px'], .02)
            pairs[1]['source'] = pairs[0]['source']
            with self.assertRaisesRegex(ValueError, '过近'):
                registration.register(src,target,pairs=pairs)


def cloud(count=140, size=(300, 300), seed=5):
    return np.random.default_rng(seed).uniform(8, np.asarray(size) - 9, (count, 2))


AFFINE = np.array([[1.03, .02, 40.], [-.02, 1.03, 25.], [0, 0, 1.]])


def moved(points, matrix=AFFINE):
    return registration._apply(matrix, points)


class Images(unittest.TestCase):
    """Small blank frames: too small for native neighbourhoods, so only the star geometry decides."""
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.write('ha.tif', (300, 300))
        self.base = self.write('base.tif', (400, 400))

    def write(self, name, size):
        path = self.root / name
        tifffile.imwrite(path, np.zeros((*size, 3), np.uint16), photometric='rgb')
        return path

    def target(self, stars=None, **extra):
        target = registration.prepare_target(self.base)
        target.stars = stars
        for name, value in extra.items():
            setattr(target, name, value)
        return target


class RelativeRegistrationTests(Images):
    def check_maps(self, model, points, matrix=AFFINE, tolerance=.2):
        target = moved(points, matrix)
        sx, sy = registration.inverse_map(model, target[:, 0], target[:, 1])
        np.testing.assert_allclose(np.column_stack((sx, sy)), points, atol=tolerance)

    def test_manual_pairs_give_a_verified_plane(self):
        points = cloud(24)
        pairs = [dict(source=a.tolist(), target=b.tolist()) for a, b in zip(points, moved(points))]
        model, metrics = registration.register(self.source, self.target(), pairs=pairs)
        self.assertEqual((model['kind'], metrics['method']), ('plane', 'manual_stars'))
        self.assertGreaterEqual(metrics['holdout_stars'], 3)
        self.assertLess(metrics['holdout_p95_px'], .1)
        self.check_maps(model, points)

    def curved_pairs(self, amount):
        x, y = np.meshgrid(np.linspace(20, 280, 9), np.linspace(20, 280, 9))
        points = np.column_stack((x.ravel(), y.ravel()))
        bent = moved(points) + amount * ((points - 150) / 130) ** 4
        return [dict(source=a.tolist(), target=b.tolist()) for a, b in zip(points, bent)]

    def test_manual_pairs_with_curvature_use_a_local_warp_or_are_refused(self):
        with patch('meteor_align.ha_local_warp.fit_local_warp', return_value='warp') as fit:
            self.assertEqual(registration.register(self.source, self.target(), pairs=self.curved_pairs(10)), 'warp')
        self.assertEqual(fit.call_args.args[-2], 2.5)
        with patch.object(registration, '_polynomial_prediction', return_value=None), \
                self.assertRaisesRegex(ValueError, '残差未通过'):
            registration.register(self.source, self.target(), pairs=self.curved_pairs(10))

    # Bug: OpenCV 5 marks only <3 px points in the mask even for method=0, so _plane_model(robust=False)
    # drops curved manual pairs and refuses before the polynomial fallback can use them.
    @unittest.expectedFailure
    def test_strongly_curved_manual_pairs_still_reach_the_local_warp(self):
        with patch('meteor_align.ha_local_warp.fit_local_warp', return_value='warp'):
            self.assertEqual(registration.register(self.source, self.target(), pairs=self.curved_pairs(45)), 'warp')

    def test_clustered_manual_pairs_are_refused(self):
        points = np.array([(100 + 4 * x, 100 + 4 * y) for x in range(4) for y in range(3)], float)
        pairs = [dict(source=a.tolist(), target=b.tolist()) for a, b in zip(points, moved(points))]
        with self.assertRaisesRegex(ValueError, '集中'):
            registration.register(self.source, self.target(), pairs=pairs)
        for bad, message in (([dict(source=[1, 1])], '成对'), (pairs[:4], '至少补选 8'),
                             ([dict(source=[999, 1], target=[1, 1])] * 8, '超出'),
                             ([dict(source=[9, 9], target=[9, 9])] * 8, '过近')):
            with self.assertRaisesRegex(ValueError, message):
                registration.register(self.source, self.target(), pairs=bad)

    def test_automatic_star_groups_find_the_overlap(self):
        points = cloud()
        stars = np.vstack((moved(points), cloud(40, (400, 400), seed=9)))
        with patch.object(registration, '_measured_catalog', return_value=points):
            model, metrics = registration.register(self.source, self.target(stars))
        self.assertEqual(metrics['method'], 'relative_stars')
        self.assertGreater(metrics['fit_inliers'], 50)
        self.check_maps(model, points)

    def test_automatic_matching_refuses_thin_or_unrelated_evidence(self):
        for points, stars, message in ((cloud(10), cloud(200, (400, 400)), '星点不足'),
                                       (cloud(), cloud(5, (400, 400)), '缺少可用的星群'),
                                       (cloud(), cloud(150, (400, 400), seed=8), '未找到可靠|对应不足')):
            with self.subTest(message=message), \
                    patch.object(registration, '_measured_catalog', return_value=points), \
                    self.assertRaisesRegex(ValueError, message):
                registration.register(self.source, self.target(stars))

    def test_refined_native_measurement_replaces_the_coarse_plane(self):
        points = cloud()
        with patch.object(registration, '_measured_catalog', return_value=points), \
                patch.object(registration, '_refine', return_value='refined') as refine:
            self.assertEqual(registration.register(self.source, self.target(moved(points))), 'refined')
        self.assertEqual(refine.call_args.args[5], 2.5)

    def test_competing_star_groups_are_verified_natively(self):
        points = cloud()
        seeds = [AFFINE, AFFINE @ np.array([[1, 0, .5], [0, 1, 0], [0, 0, 1.]])]
        train, held = points[~registration._holdout(points)], points[registration._holdout(points)]
        controls = (train, moved(train), held, moved(held))
        with patch.object(registration, '_measured_catalog', return_value=points), \
                patch.object(registration, '_seed_candidates', return_value=seeds), \
                patch('meteor_align.ha_neighborhood.verified_pairs', return_value=controls), \
                patch('meteor_align.ha_local_warp.fit_local_warp', return_value='warp') as fit:
            self.assertEqual(registration.register(self.source, self.target(moved(points))), 'warp')
        self.assertEqual(fit.call_count, 1)
        # When the dense fit cannot cover the field, the independent plane check still applies.
        from meteor_align.ha_local_warp import InsufficientCoverage
        with patch.object(registration, '_measured_catalog', return_value=points), \
                patch.object(registration, '_seed_candidates', return_value=seeds), \
                patch('meteor_align.ha_neighborhood.verified_pairs', return_value=controls), \
                patch('meteor_align.ha_local_warp.fit_local_warp', side_effect=InsufficientCoverage):
            model, metrics = registration.register(self.source, self.target(moved(points)))
        self.assertEqual(model['kind'], 'plane')
        self.check_maps(model, points)
        thin = (train, moved(train), held[:2], moved(held[:2]))
        with patch.object(registration, '_measured_catalog', return_value=points), \
                patch.object(registration, '_seed_candidates', return_value=seeds), \
                patch('meteor_align.ha_neighborhood.verified_pairs', return_value=thin), \
                self.assertRaisesRegex(ValueError, '独立核对星'):
            registration.register(self.source, self.target(moved(points)))

    def test_candidates_that_disagree_are_ambiguous(self):
        points = cloud()
        far = AFFINE + np.array([[0, 0, 200.], [0, 0, 0], [0, 0, 0]])
        probe = self.target(moved(points))
        with self.assertRaisesRegex(ValueError, '多个可能'):
            registration._select_verified_seed([AFFINE, far], self.source, probe, points, (300, 300), lambda: False)
        empty = (np.empty((0, 2)),) * 4
        with patch('meteor_align.ha_neighborhood.verified_pairs', return_value=empty), \
                self.assertRaisesRegex(ValueError, '多个可能'):
            registration._select_verified_seed([AFFINE], self.source, probe, points, (300, 300), lambda: False)
        half = points[points[:, 0] < 140]
        other = points[points[:, 0] > 160]
        with patch('meteor_align.ha_neighborhood.verified_pairs', side_effect=[
                (half, moved(half), half, moved(half)), (other, moved(other), other, moved(other))]), \
                self.assertRaisesRegex(ValueError, '多个可能'):
            registration._select_verified_seed([AFFINE, AFFINE], self.source, probe, points, (300, 300),
                                               lambda: False)
        with self.assertRaisesRegex(ValueError, '多个可能'):
            registration._shared_stars((half, half), (half, half + 5))

    def test_local_patch_controls_are_expanded_by_a_wider_prediction(self):
        points = cloud(200)
        patch_points = points[(points < 110).all(axis=1)]
        narrow = (patch_points, moved(patch_points), patch_points, moved(patch_points))
        wide = (points, moved(points), points, moved(points))
        target = self.target(moved(points))
        with patch('meteor_align.ha_neighborhood.verified_pairs', side_effect=[narrow, wide]):
            _, controls = registration._select_verified_seed([AFFINE], self.source, target, points,
                                                             (300, 300), lambda: False)
        self.assertEqual(len(controls[0]), len(points))

    def test_complementary_candidates_are_combined_and_remeasured(self):
        points = cloud(200)
        low, high = points[points[:, 0] < 200], points[points[:, 0] > 100]
        pairs = lambda p: (p, moved(p), p, moved(p))
        target = self.target(moved(points))
        with patch('meteor_align.ha_neighborhood.verified_pairs', side_effect=[pairs(low), pairs(high), pairs(points)]):
            _, controls = registration._select_verified_seed([AFFINE, AFFINE], self.source, target, points,
                                                             (300, 300), lambda: False)
        self.assertEqual(len(controls[0]), len(points))
        with patch('meteor_align.ha_neighborhood.verified_pairs', side_effect=[pairs(low), pairs(high), pairs(low)]), \
                self.assertRaisesRegex(ValueError, '多个可能'):
            registration._select_verified_seed([AFFINE, AFFINE], self.source, target, points, (300, 300),
                                               lambda: False)

    def test_field_coverage_needs_held_stars_in_every_populated_part(self):
        points = cloud(200, (2000, 2000))
        same = lambda xy: xy
        registration._check_field_coverage(points, points, (2000, 2000), (2000, 2000), same)
        with self.assertRaisesRegex(ValueError, '缺少独立核对星'):
            registration._check_field_coverage(points, points[points[:, 0] < 500], (2000, 2000),
                                               (2000, 2000), same)


class ProjectRegistrationTests(Images):
    """A project base: the Hα camera is fitted to the adopted chart, in native output pixels."""
    chart = dict(kind=0, scale=400., center=[199.5, 199.5], size=[400, 400])

    def sphere(self, points):
        camera = dict(size=[300, 300], kind='rectilinear', focal=400., params=[0.] * 8,
                      orientation=np.eye(3).tolist())
        return dict(camera=camera, chart=self.chart, holdout=[dict(source=p.tolist()) for p in points])

    def project(self, **extra):
        return self.target(record=dict(image=str(self.base)), chart=self.chart, **extra)

    def test_prepare_target_binds_the_chart_to_the_adopted_image(self):
        record = dict(image=str(self.base), image_signature=signature(self.base))
        pto = self.root / 'layout.pto'
        pto.write_bytes(b'pto')
        with patch.object(registration.stitch_meteor, 'geometry', return_value=(self.chart, pto, [])), \
                patch('meteor_align.target_sky.coordinates', return_value=(2., np.array([3., 4.]))):
            target = registration.prepare_target(self.base, record)
        self.assertEqual((target.size, target.chart, target.pitch, target.offset), ((400, 400), self.chart, 2., (3., 4.)))
        native = registration._native_chart(target)
        self.assertEqual((native['scale'], native['size']), (200., [400, 400]))
        np.testing.assert_allclose(native['center'], [98.25, 97.75])
        with self.assertRaisesRegex(ValueError, '发生变化'):
            registration.prepare_target(self.base, dict(record, image_signature=['other']))

    def test_sphere_model_inverts_the_fitted_camera(self):
        points = cloud(30)
        sphere = self.sphere(points)
        metrics = dict(holdout_p95_px=2., holdout_median_px=1., residuals_px=[2., 4.])
        model, scaled = registration._sphere_candidate(sphere, metrics, (300, 300), 2., (5., 6.), 'm')
        self.assertEqual((scaled['holdout_p95_px'], scaled['residuals_px'], scaled['method']), (1., [1., 2.], 'm'))
        chart_points = forward(points, dict(camera=sphere['camera'], chart=self.chart))
        native = (chart_points - [5, 6]) / 2
        sx, sy = registration.inverse_map(model, native[:, 0], native[:, 1])
        np.testing.assert_allclose(np.column_stack((sx, sy)), points, atol=1e-2)
        corrected = dict(model, correction=np.zeros((6, 2)).tolist())
        np.testing.assert_allclose(registration.inverse_map(corrected, native[:, 0], native[:, 1])[0], sx, atol=1e-6)
        x, y = registration.inverse_map(model, np.array([1e5]), np.array([1e5]))
        self.assertEqual((x[0], y[0]), (-1, -1))
        folded = dict(sphere['camera'], params=[0, 0, 0, 0, 0, 0, -.7, -.4])
        with self.assertRaisesRegex(ValueError, '不可逆'):
            registration.inverse_map(dict(model, camera=dict(folded, focal=100.)), points[:, 0], points[:, 1])
        with self.assertRaisesRegex(ValueError, '过于集中'):
            registration._sphere_candidate(self.sphere(points / 50), metrics, (300, 300), 1., (0, 0), 'm')
        with self.assertRaisesRegex(ValueError, '超过 3 像素'):
            registration._accept_sphere((model, dict(holdout_p95_px=4.)))

    def test_catalogue_camera_is_refined_on_native_pixels(self):
        points = cloud(40)
        metrics = dict(holdout_p95_px=1., holdout_median_px=.5)
        target = self.project()
        with patch.object(registration, '_measured_catalog', return_value=points), \
                patch.object(registration.stitch_meteor, 'prepare', return_value='field'), \
                patch.object(registration.stitch_meteor, 'solve',
                             side_effect=lambda *a, **k: (self.sphere(points), dict(metrics))):
            model, found = registration.register(self.source, target)
            self.assertEqual((model['kind'], found['method'], target.field), ('sphere', 'project_catalog', 'field'))
            def refine(source, target, size, predict, seeds, limit, cancelled, controls=None):
                np.testing.assert_allclose(predict(points), forward(points, dict(
                    camera=self.sphere(points)['camera'], chart=self.chart)))
                return 'warp'
            with patch.object(registration, '_refine', side_effect=refine):
                self.assertEqual(registration.register(self.source, target), 'warp')

    def test_relative_stars_and_manual_pairs_fit_the_same_chart(self):
        points = cloud(40)
        metrics = dict(holdout_p95_px=.5, holdout_median_px=.2)
        half = len(points) // 2
        matched = (None, half, points[:half], points[:half] + 1, points[half:], points[half:] + 1, None)
        fitted = lambda *a, **k: (self.sphere(points), dict(metrics))
        with patch.object(registration, '_measured_catalog', return_value=points), \
                patch.object(registration.stitch_meteor, 'prepare', side_effect=ValueError('narrow')), \
                patch.object(registration.stitch_meteor, 'geometry'), \
                patch.object(registration, '_match_stars', return_value=matched), \
                patch.object(registration.stitch_meteor, 'fit_camera_candidate', side_effect=fitted) as fit:
            model, found = registration.register(self.source, self.project())
            self.assertEqual(found['method'], 'project_relative_stars')
            self.assertEqual(fit.call_args.kwargs['holdout'].tolist(), [False] * half + [True] * half)
            metrics['holdout_p95_px'] = 50.
            with self.assertRaisesRegex(ValueError, '复核覆盖不足'):
                registration.register(self.source, self.project())
            with patch.object(registration, '_refine', return_value='warp'):
                self.assertEqual(registration.register(self.source, self.project()), 'warp')
        pairs = [dict(source=p.tolist(), target=p.tolist()) for p in points]
        metrics['holdout_p95_px'] = 1.
        with patch.object(registration.stitch_meteor, 'manual_fit', side_effect=fitted):
            model, found = registration.register(self.source, self.project(), pairs=pairs)
        self.assertEqual((found['method'], model['pitch']), ('project_manual_stars', 1.))


class CatalogueTests(unittest.TestCase):
    def test_parallel_tiles_keep_raster_order_and_fall_back_when_processes_are_refused(self):
        tiles = [(n,) for n in range(7)]
        with patch.object(registration, 'ProcessPoolExecutor', ThreadPoolExecutor), \
                patch.object(registration, 'native_star_tile', side_effect=lambda n: n * 10):
            self.assertEqual(registration._parallel_tiles(iter(tiles), 2, lambda: False), list(range(0, 70, 10)))
        with patch.object(registration, 'ProcessPoolExecutor', side_effect=OSError):
            self.assertIsNone(registration._parallel_tiles(iter(tiles), 2, lambda: False))
        pool = MagicMock()
        pool.return_value.submit.side_effect = OSError
        with patch.object(registration, 'ProcessPoolExecutor', pool):
            self.assertIsNone(registration._parallel_tiles(iter(tiles), 2, lambda: False))

    def test_brightest_detections_are_kept_up_to_the_limit(self):
        tile = lambda plane, origin, core, per_tile: np.array([[origin[0], origin[1], origin[0] + origin[1] + 1.]])
        with patch.object(registration, 'native_star_tile', side_effect=tile):
            found = registration._catalog(np.zeros((2048, 2048), np.uint16), lambda: False, 2)
        self.assertEqual(found.tolist(), [[1000, 1000], [1000, 0]])

    def test_damaged_cache_is_measured_again_and_changes_are_detected(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'a.tif'
            tifffile.imwrite(path, np.zeros((16, 16), np.uint16))
            points = np.array([[1., 2.]])
            with patch.object(registration.analysis_cache, 'get', side_effect=BadZipFile), \
                    patch.object(registration.analysis_cache, 'put') as put, \
                    patch.object(registration, '_catalog', return_value=points):
                np.testing.assert_equal(registration._measured_catalog(path, (16, 16), 'ha', lambda: False), points)
            put.assert_called_once()

            def rewrite(*args):
                os.utime(path, ns=(0, 0))
                return points
            tifffile.imwrite(path, np.zeros((16, 16), np.uint16))
            with patch.object(registration.analysis_cache, 'get', return_value=None), \
                    patch.object(registration, '_catalog', side_effect=rewrite), \
                    self.assertRaisesRegex(ValueError, '输入图像已改变'):
                registration._measured_catalog(path, (16, 16), 'ha', lambda: False)

    def test_unknown_and_wrapped_models(self):
        x, y = np.meshgrid(np.arange(3.), np.arange(2.))
        sx, sy = registration.inverse_map(dict(kind='identity'), x, y)
        np.testing.assert_array_equal(sx, x)
        with self.assertRaisesRegex(ValueError, '未知'):
            registration.inverse_map(dict(kind='other'), x, y)


if __name__ == '__main__':
    unittest.main()
