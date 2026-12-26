"""Catalogue solve against a synthetic sky: a model is published only when held-out stars agree."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile
from PIL import ImageCms

from meteor_align import catalog_solver as cs

CENTER = (100., 20.)
SETTINGS = dict(ra_deg=CENTER[0], dec_deg=CENTER[1], focal_mm=35, sensor_width_mm=36,
                search_radius_deg=0, date='2025-10-20')
EPOCH = cs.validate_settings(SETTINGS)['epoch']


def synthetic_sky(count=2400, radius=55., seed=3):
    """Catalogue rows [hip, ra, dec, mag, pmra, pmdec] spread evenly over a cap around CENTER."""
    rng = np.random.default_rng(seed)
    forward, east, north = cs.basis(*CENTER)
    z = rng.uniform(np.cos(np.deg2rad(radius)), 1, count)
    phi = rng.uniform(0, 2 * np.pi, count)
    s = np.sqrt(1 - z * z)
    v = z[:, None] * forward + s[:, None] * (np.cos(phi)[:, None] * east + np.sin(phi)[:, None] * north)
    mag = np.sort(rng.uniform(1.5, 7.5, count))
    ra = np.degrees(np.arctan2(v[:, 1], v[:, 0])) % 360
    dec = np.degrees(np.arcsin(v[:, 2]))
    return np.column_stack((np.arange(1, count + 1), ra, dec, mag, np.zeros((count, 2))))


def camera(catalog, size, focal_mm, roll_deg=4.):
    """True pixel of every catalogue star for a pinhole camera looking at CENTER."""
    width, height = size
    forward, east, north = cs.basis(*CENTER)
    c, s = np.cos(np.deg2rad(roll_deg)), np.sin(np.deg2rad(roll_deg))
    east, north = c * east + s * north, c * north - s * east
    v = cs.vectors(catalog[:, 1:3])
    f = width * focal_mm / 36
    with np.errstate(divide='ignore', invalid='ignore'):
        pixels = np.column_stack((width / 2 + f * (v @ east) / (v @ forward),
                                  height / 2 - f * (v @ north) / (v @ forward)))
    visible = (v @ forward > .2) & np.all((pixels > 6) & (pixels < [width - 7, height - 7]), axis=1)
    return pixels, visible


def star_image(path, pixels, visible, size, mag):
    width, height = size
    image = np.full((height, width), 800., np.float32)
    image += np.random.default_rng(1).normal(0, 12, image.shape)
    for (x, y), m in zip(pixels[visible], mag[visible]):
        ix, iy = int(round(x)), int(round(y))
        gy, gx = np.mgrid[iy - 4:iy + 5, ix - 4:ix + 5]
        peak = 40000 * 10 ** (-.18 * (m - 1.5))
        image[iy - 4:iy + 5, ix - 4:ix + 5] += peak * np.exp(-((gx - x) ** 2 + (gy - y) ** 2) / 3.)
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()
    tifffile.imwrite(path, np.dstack([image.clip(0, 60000).astype(np.uint16)] * 3),
                     photometric='rgb', iccprofile=icc)


class SyntheticSkyCase(unittest.TestCase):
    """A CatalogSolver reading the synthetic catalogue, with the disk star cache off."""
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory(prefix='catalog-')
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.catalog = synthetic_sky()
        for target in (patch.dict(cs._CATALOGS, {EPOCH: (cls.catalog, cs.vectors(cls.catalog[:, 1:3]))}),
                       patch('meteor_align.analysis_cache.get', return_value=None),
                       patch('meteor_align.analysis_cache.put')):
            target.start()
            cls.addClassCleanup(target.stop)

    @classmethod
    def frame(cls, name, size=(1500, 1000), focal=35, roll=4.):
        pixels, visible = camera(cls.catalog, size, focal, roll)
        path = cls.root / name
        star_image(path, pixels, visible, size, cls.catalog[:, 3])
        return str(path), pixels, visible

    def assert_maps_the_sky(self, record, pixels, visible, tolerance=2.):
        model = cs.bound_model(record, record['_path'])
        predicted = model.sky_to_pixel_points(self.catalog[visible, 1:3])
        self.assertLess(np.percentile(np.linalg.norm(predicted - pixels[visible], axis=1), 95), tolerance)


class HintedSolveTest(SyntheticSkyCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.path, cls.pixels, cls.visible = cls.frame('frame.tif')
        cls.messages = []
        cls.solver = cs.CatalogSolver(SETTINGS, cls.messages.append)
        cls.record, cls.state = cls.solver.solve(cls.path, cls.root / 'model')

    def test_published_model_reproduces_the_camera(self):
        self.assert_maps_the_sky(dict(self.record, _path=self.path), self.pixels, self.visible)
        metrics = self.record['validation']
        self.assertGreaterEqual(metrics['heldout'], 12)
        self.assertLessEqual(metrics['p95_px'], 3)
        self.assertTrue((self.root / 'model.json').exists())
        self.assertFalse((self.root / 'model_candidate.json').exists())
        pairs = json.loads((self.root / 'model_validation.json').read_text('utf-8'))['pairs']
        self.assertTrue(all(p['heldout'] == (p['hip'] % 4 == 0) for p in pairs))
        self.assertTrue(self.messages)

    def test_existing_outputs_are_never_overwritten(self):
        before = (self.root / 'model.json').read_bytes()
        with self.assertRaises(FileExistsError):
            self.solver.solve(self.path, self.root / 'model', initial_state=self.state)
        self.assertEqual((self.root / 'model.json').read_bytes(), before)

    def test_adopted_model_gives_a_seed_that_solves_the_next_frame(self):
        center, matrix = self.solver.state_from_model(self.record, self.path)
        projected = cs.transform_points(matrix, cs.plane(self.catalog[:, 1:3], center))
        self.assertLess(np.median(np.linalg.norm(projected[self.visible] - self.pixels[self.visible], axis=1)), 2)
        path, pixels, visible = self.frame('next.tif', roll=5.)
        # The reference-to-frame transform is the roll about the image centre.
        a = np.deg2rad(1.)
        turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.]])
        shift = np.array([[1, 0, 750], [0, 1, 500], [0, 0, 1.]])
        relative = shift @ turn @ np.linalg.inv(shift)
        best = min((relative, np.linalg.inv(relative)), key=lambda m: np.median(np.linalg.norm(
            cs.transform_points(np.linalg.inv(m) @ matrix, cs.plane(self.catalog[visible, 1:3], center))
            - pixels[visible], axis=1)))
        record, _ = self.solver.solve(path, self.root / 'next', (center, matrix), self.path, relative_matrix=best)
        self.assert_maps_the_sky(dict(record, _path=path), pixels, visible)

    def test_sky_mask_limits_evidence_and_a_tiny_region_is_refused(self):
        mask = np.zeros((100, 150), bool)
        mask[:60] = True
        with patch.object(self.solver, 'sky_mask', mask):
            record, _ = self.solver.solve(self.path, self.root / 'masked', initial_state=self.state)
        self.assertEqual(record['validation']['scope'], 'sky region only; no terrain calibration')
        self.assertAlmostEqual(record['validation']['sky_fraction'], .6)
        pairs = json.loads((self.root / 'masked_validation.json').read_text('utf-8'))['pairs']
        self.assertLess(max(p['pixel'][1] for p in pairs), 601)

    def test_shared_lens_profile_is_kept_while_the_pointing_is_refitted(self):
        path, pixels, visible = self.frame('shared.tif')
        with patch.object(self.solver, 'fixed_profile_record', (self.record, self.path), create=True):
            record, _ = self.solver.solve(path, self.root / 'shared', initial_state=self.state)
        self.assert_maps_the_sky(dict(record, _path=path), pixels, visible)
        profiles = [cs.bound_model(r, p).camera_calibration_profile.scale_x_px
                    for r, p in ((self.record, self.path), (record, path))]
        self.assertAlmostEqual(*profiles)
        small, _, _ = self.frame('other-size.tif', size=(1200, 800))
        center, matrix = self.state
        scaled = (center, np.diag([.8, .8, 1.]) @ matrix)
        with patch.object(self.solver, 'fixed_profile_record', (self.record, self.path), create=True):
            with self.assertRaisesRegex(ValueError, '尺寸不一致'):
                self.solver.solve(small, self.root / 'mismatch', initial_state=scaled)
        self.assertFalse((self.root / 'mismatch.json').exists())

    def test_seed_from_a_model_uses_only_stars_inside_the_sky_mask(self):
        mask = np.zeros((100, 150), bool)
        mask[:, :75] = True
        center, matrix = self.solver.state_from_model(self.record, self.path, sky_mask=mask)
        projected = cs.transform_points(matrix, cs.plane(self.catalog[:, 1:3], center))
        left = self.visible & (self.pixels[:, 0] < 750)
        self.assertLess(np.median(np.linalg.norm(projected[left] - self.pixels[left], axis=1)), 2)

    def test_gaussian_core_centroids_solve_the_same_frame(self):
        with patch.dict(self.solver.settings, centroid_method='gaussian_core'):
            record, _ = self.solver.solve(self.path, self.root / 'gaussian', initial_state=self.state)
        self.assert_maps_the_sky(dict(record, _path=self.path), self.pixels, self.visible)

    def test_observation_date_outside_the_supported_years_is_refused(self):
        with self.assertRaisesRegex(ValueError, '1900'):
            cs.validate_settings(dict(SETTINGS, date='1850-01-01'))

    def test_wrong_seed_publishes_nothing(self):
        center, matrix = self.state
        wrong = np.array([[1, 0, 400.], [0, 1, 300.], [0, 0, 1.]]) @ matrix @ np.diag([-1., 1, 1])
        with self.assertRaises(cs.CatalogSolveFailure) as caught:
            self.solver.solve(self.path, self.root / 'wrong', initial_state=(center, wrong))
        self.assertTrue(caught.exception.flags)
        self.assertFalse((self.root / 'wrong.json').exists())

    def test_too_few_stars_and_tiny_images_are_refused(self):
        blank = self.root / 'blank.tif'
        star_image(blank, self.pixels, np.zeros(len(self.pixels), bool), (600, 400), self.catalog[:, 3])
        with self.assertRaises(cs.CatalogSolveFailure) as caught:
            self.solver.solve(str(blank), self.root / 'blank', initial_state=self.state)
        self.assertEqual(caught.exception.flags, ['insufficient_centroids'])
        with self.assertRaises(cs.CatalogSolveFailure) as caught:
            self.solver.locate(np.full((400, 600, 3), 800, np.uint16))
        self.assertIn('insufficient_centroids', caught.exception.flags)
        self.assertIn('seed_search', caught.exception.flags)
        small = self.root / 'small.tif'
        star_image(small, self.pixels, np.zeros(len(self.pixels), bool), (200, 200), self.catalog[:, 3])
        with self.assertRaisesRegex(ValueError, '尺寸过小'):
            self.solver.solve(str(small), self.root / 'small')
        with self.assertRaises(cs.CatalogSolveFailure) as caught:
            self.solver.solve(self.path, self.root / 'seedless', seed_only=True)
        self.assertEqual(caught.exception.flags, ['seed_geometry'])

    def test_blind_search_failure_falls_back_only_when_a_hint_is_allowed(self):
        failure = cs.CatalogSolveFailure('盲解失败', 'seed_search')
        with patch('meteor_align.blind_solver.locate', side_effect=failure), \
             patch.object(self.solver, 'locate_hinted', return_value='hinted') as hinted:
            with patch.dict(self.solver.settings, blind_enabled=True):
                with self.assertRaisesRegex(cs.CatalogSolveFailure, '盲解失败'):
                    self.solver.locate(None)
                hinted.assert_not_called()
            with patch.dict(self.solver.settings, blind_enabled=True, hint_search_enabled=True):
                self.assertEqual(self.solver.locate(None), 'hinted')

    def test_hint_regions_are_tried_in_order_and_settings_restored(self):
        original = self.solver.settings
        seen = []

        def hinted(image):
            seen.append((self.solver.settings['ra_deg'], self.solver.settings['dec_deg']))
            if len(seen) == 1:
                raise cs.CatalogSolveFailure('no', 'seed_search')
            return 'found'
        with patch.dict(original, hint_regions=[(1, 2), (3, 4)]), \
             patch.object(self.solver, 'locate_hinted', side_effect=hinted):
            self.assertEqual(self.solver.locate(None), 'found')
        self.assertEqual(seen, [(1, 2), (3, 4)])
        self.assertIs(self.solver.settings, original)


class WideSolveTest(SyntheticSkyCase):
    def test_14mm_frame_is_validated_with_edge_stars(self):
        path, pixels, visible = self.frame('wide.tif', size=(2400, 1600), focal=14)
        solver = cs.CatalogSolver(dict(SETTINGS, focal_mm=14))
        self.assertEqual(solver.wide_association_version,
                         (cs.WIDE_DETECTION_VERSION, cs.WIDE_ASSOCIATION_VERSION))
        xy = cs.plane(self.catalog[visible, 1:3], CENTER)
        matrix, _ = cs.cv2.findHomography(xy, pixels[visible])
        record, _ = solver.solve(path, self.root / 'wide', initial_state=(list(CENTER), matrix))
        metrics = record['validation']
        self.assertEqual(len(metrics['edge_holdout_quadrants']), 4)
        self.assertGreater(metrics['edge_heldout'], 0)
        self.assertLessEqual(metrics['edge_max_px'], 8)
        self.assertEqual(record['solver_settings']['focal_mm'], 14.)
        self.assertTrue((self.root / 'wide_association.json').exists())
        self.assert_maps_the_sky(dict(record, _path=path), pixels, visible, 3.)


class WideRecenterTest(SyntheticSkyCase):
    def setUp(self):
        self.solver = cs.CatalogSolver(dict(SETTINGS, focal_mm=14))
        self.failure = cs.CatalogSolveFailure('保留星未通过', 'holdout_accuracy')
        self.path = str(self.root / 'input.bin')
        Path(self.path).write_bytes(b'x')
        clipped = {0: dict(samples=5, outside=5)}
        for target in (patch.object(cs, '_catalog_correspondences',
                                    return_value=(np.arange(40), np.arange(40))),
                       patch.object(cs, '_wide_image_center', return_value=([105, 4], np.eye(3))),
                       patch.object(cs, '_wide_seed_clipping', return_value=clipped)):
            target.start()
            self.addCleanup(target.stop)

    def recenter(self, signature=None):
        return self.solver._try_wide_recenter(
            self.path, self.root / self.id().rsplit('.', 1)[1], (list(CENTER), np.eye(3)), (600, 400),
            None, None, 35, [0], signature or cs.signature(self.path), self.failure)

    def test_clipped_quadrant_retries_once_with_the_new_tangent_plane(self):
        with patch.object(self.solver, 'solve', return_value=({}, 'state')) as solve:
            record, state = self.recenter()
        self.assertEqual(state, 'state')
        self.assertEqual(record['wide_recenter']['target_center'], [105, 4])
        self.assertEqual(solve.call_args.kwargs['_wide_retry']['seed'][0], [105, 4])

    def test_failed_retry_reports_both_reasons_and_flags(self):
        second = cs.CatalogSolveFailure('仍未通过', 'edge_holdout_coverage')
        with patch.object(self.solver, 'solve', side_effect=second), \
             self.assertRaises(cs.CatalogSolveFailure) as caught:
            self.recenter()
        self.assertIn('仍未通过', str(caught.exception))
        self.assertEqual(sorted(caught.exception.flags), ['edge_holdout_coverage', 'holdout_accuracy'])

    def test_original_failure_stands_without_a_clipped_quadrant(self):
        with patch.object(cs, '_wide_seed_clipping', return_value={0: dict(samples=5, outside=1)}), \
             self.assertRaises(cs.CatalogSolveFailure) as caught:
            self.recenter()
        self.assertIs(caught.exception, self.failure)
        with patch.object(cs, '_catalog_correspondences', return_value=(np.arange(3), np.arange(3))), \
             self.assertRaises(cs.CatalogSolveFailure) as caught:
            self.recenter()
        self.assertIs(caught.exception, self.failure)

    def test_changed_input_is_refused(self):
        with self.assertRaisesRegex(ValueError, '输入改变'):
            self.recenter(signature=['other'])


class CatalogFileTest(unittest.TestCase):
    def test_catalogue_is_filtered_sorted_and_moved_to_the_observation_epoch(self):
        def line(hip, ra, dec, mag, pmra, pmdec):
            row = [' '] * 120
            for start, end, value in ((8, 14, hip), (51, 63, ra), (64, 76, dec), (41, 46, mag),
                                      (87, 95, pmra), (96, 104, pmdec)):
                row[start:end] = f'{value:>{end - start}}'
            return ''.join(row) + '\n'
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / 'resources/catalogs'
            folder.mkdir(parents=True)
            (folder / 'hip_main.dat').write_text(
                line(2, 10., 0., 5.0, 0, 0) + line(1, 20., 0., 2.0, 3600000, 3600000)
                + line(3, 30., 0., 9.0, 0, 0) + 'garbage\n', 'latin1')
            settings = dict(SETTINGS, date='2001-04-02')
            epoch = cs.validate_settings(settings)['epoch']
            with patch.object(cs, '__file__', str(Path(temp) / 'meteor_align/catalog_solver.py')), \
                 patch.dict(cs._CATALOGS, clear=True):
                solver = cs.CatalogSolver(settings)
                again = cs.CatalogSolver(settings)
        self.assertIs(again.catalog, solver.catalog)
        self.assertEqual(solver.catalog[:, 0].tolist(), [1, 2])  # brightest first, mag 9 dropped
        # 1000 mas/s-scaled motion: one degree per year since 1991.25.
        np.testing.assert_allclose(solver.catalog[0, 1:3], [20 + epoch - 1991.25, epoch - 1991.25], atol=1e-3)
        with self.assertRaises(InterruptedError):
            with patch.dict(cs._CATALOGS, {epoch: (solver.catalog, solver.catalog_vectors)}):
                cs.CatalogSolver(settings, cancelled=lambda: True)


class CatalogJobTest(unittest.TestCase):
    """Base first, a failing frame does not stop the rest, and only verified models are handed back."""
    CURRENT = dict(validation='earlier')

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.output = Path(temp.name) / 'job'
        source = lambda name, **extra: dict(id=name, path=name, content_role='sky', **extra)
        self.project = dict(reference='base', reference_astrometry=None, sources=[
            source('good'), source('bad', astrometry=self.CURRENT), source('cached', astrometry=self.CURRENT),
            dict(id='land', path='land', content_role='ground'), source('off', enabled=False)])
        self.settings = dict(SETTINGS)
        self.results = []
        target = patch.object(cs, 'model_current', side_effect=lambda model, path: model is not None and path != 'bad')
        target.start()
        self.addCleanup(target.stop)

    def run_job(self, solver_class, **extra):
        return cs.run_catalog_job(self.project, dict(self.settings, **extra), self.output,
                                  lambda *args: self.results.append(args), solver_class=solver_class)

    class Solver:
        def __init__(self, settings, progress, cancelled):
            pass

        def check_cancel(self):
            pass

        def state_from_model(self, record, path):
            return 'state'

        def solve(self, path, stem, state=None, reference=None):
            if path == 'bad':
                raise ValueError('no stars')
            return dict(validation=dict(path=path)), 'state'

    def test_each_source_gets_its_own_outcome(self):
        manifest = self.run_job(self.Solver)
        self.assertEqual([(r['id'], r['status']) for r in manifest['results']],
                         [('reference', 'solved'), ('good', 'solved'), ('bad', 'failed'),
                          ('cached', 'reused'), ('land', 'skipped')])
        self.assertEqual(manifest['status'], 'completed_with_failures')
        self.assertEqual([index for index, *_ in self.results], [-1, 0, 1, 2, 3])
        self.assertIsNone(self.results[2][1])
        self.assertEqual(json.loads((self.output / 'solve-result.json').read_text('utf-8')), manifest)

    def test_a_current_base_model_is_reused_and_independent_runs_skip_it(self):
        self.project['reference_astrometry'] = self.CURRENT
        manifest = self.run_job(self.Solver)
        self.assertEqual(manifest['results'][0]['status'], 'reused')
        manifest = self.run_job(self.Solver, independent=True)
        self.assertEqual(manifest['results'][0]['id'], 'good')

    def test_cancel_and_setup_failures_are_recorded(self):
        class Cancelling(self.Solver):
            def check_cancel(self):
                raise InterruptedError('stopped')

        class Broken(self.Solver):
            def __init__(self, *args):
                raise OSError('no catalogue')

        class Interrupted(self.Solver):
            def solve(self, path, *args):
                if path == 'good':
                    raise InterruptedError('stopped')
                return {}, 'state'

        for solver, status in ((Cancelling, 'cancelled'), (Broken, 'failed'), (Interrupted, 'cancelled')):
            with self.subTest(solver=solver.__name__):
                manifest = self.run_job(solver)
                self.assertEqual(manifest['status'], status)
                self.assertTrue(manifest['reason'])

    def test_batch_neighbors_hands_the_job_to_the_batch_solver(self):
        with patch('meteor_align.batch_solver.run_batch_job', return_value='batch') as batch:
            self.assertEqual(self.run_job(self.Solver, batch_neighbors=True), 'batch')
        self.assertTrue(batch.call_args.args[1]['batch_neighbors'])


if __name__ == '__main__':
    unittest.main()
