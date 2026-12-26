from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np
from scipy.spatial import cKDTree
import tifffile

from meteor_align.panorama_faint_stars import FaintStarMatcher, StarCatalogue, detect_stars, match_stars
from meteor_align.tiff_luminance import LuminanceReader


class NativeStarsTest(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(101)
        self.xy = np.array([(x, y) for x in range(44, 440, 55) for y in range(38, 320, 50)])
        self.xy = self.xy + rng.uniform(-8, 8, self.xy.shape)
        self.shift = np.array([4.3, -2.7])

    def frame(self, shift, seed):
        rng = np.random.default_rng(seed)
        y, x = np.indices((360, 480))
        native = 1040 + rng.normal(0, 1.2, x.shape)
        for i, (cx, cy) in enumerate(self.xy + shift):
            native += (38 + i) * np.exp(-((x - cx)**2 + (y - cy)**2) / (2 * 1.4**2))
        native[21, 24] = 1260  # An isolated hot pixel can survive a matched filter.
        return native.round().astype(np.uint16)

    def test_native_tiff_centroids_survive_single_8bit_code_and_reject_hot_pixel(self):
        with TemporaryDirectory(dir=Path.cwd()) as folder:
            paths = [Path(folder) / f'{i}.tif' for i in range(2)]
            for i, shift in enumerate((np.zeros(2), self.shift)):
                plane = self.frame(shift, i)
                self.assertEqual(np.unique(plane >> 8).tolist(), [4])
                tifffile.imwrite(paths[i], np.repeat(plane[:, :, None], 3, axis=2), photometric='rgb')
            reader = LuminanceReader(paths)
            reader.get_full_raw = Mock(wraps=reader.get_full_raw)
            finder = FaintStarMatcher(reader)
            self.assertEqual(finder.match((0, 1), []).shape, (0, 4))
            reader.get_full_raw.assert_not_called()
            # A ground-seeded preliminary solution has a coherent offset from the stars.
            locations = self.xy[[0, 4, 11, 25, 37, 46]]
            seeds = np.c_[locations, locations + self.shift + [36, -24]]
            controls = finder.match((0, 1), seeds)
            self.assertGreaterEqual(len(controls), 12)
            self.assertLess(np.max(np.linalg.norm(controls[:, 2:] - controls[:, :2] - self.shift, axis=1)), .25)
            self.assertLess(cKDTree(self.xy).query(controls[:, :2])[0].max(), .25)
            for cat in finder.catalogues.values():
                self.assertGreater(cKDTree(cat.xy).query([24, 21])[0], 8)
            self.assertEqual(finder.stats['faint_star_matches_below_8bit_step'], len(controls))
            finder.match((0, 1), seeds)
            self.assertEqual(reader.get_full_raw.call_count, 2)

    def test_sky_mask_and_unrelated_star_fields(self):
        native = self.frame(np.zeros(2), 3)
        snapshot = native.copy()
        mask = np.zeros((18, 24), np.float32)
        mask[:9] = 1.
        stars = detect_stars(native, mask)
        self.assertGreater(len(stars.xy), 12)
        self.assertLess(stars.xy[:, 1].max(), 180.)
        np.testing.assert_array_equal(snapshot, native)
        other = np.random.default_rng(3290).uniform([0, 0], [480, 360], (len(stars.xy), 2))
        decoys = StarCatalogue(other, stars.below_8bit_step, stars.low_snr)
        anchors = self.xy[[0, 4, 20, 25, 37, 46]]
        self.assertEqual(match_stars(stars, decoys, np.c_[anchors, anchors]).shape, (0, 4))

    def test_masked_and_uncovered_areas_yield_no_stars(self):
        native = self.frame(np.zeros(2), 3)
        self.assertEqual(len(detect_stars(native, np.zeros((18, 24), np.float32)).xy), 0)
        self.assertEqual(len(detect_stars(native, coverage=np.zeros(native.shape, bool)).xy), 0)

    def test_weak_evidence_never_produces_matches(self):
        def catalogue(points):
            flags = np.zeros(len(points), bool)
            return StarCatalogue(np.asarray(points, float), flags, flags)
        rng = np.random.default_rng(5)
        xy = rng.uniform(0, 500, (30, 2))
        seeds = np.c_[xy[:8], xy[:8]]
        line = np.c_[np.linspace(10, 900, 30), np.full(30, 200.)]
        cases = (
            (catalogue(xy[:6]), catalogue(xy[:6]), seeds),                      # too few stars
            (catalogue(xy), catalogue(xy + 5000), seeds),                       # no predicted overlap
            (catalogue(xy), catalogue(rng.uniform(0, 500, (30, 2))), seeds),    # unrelated fields
            (catalogue(line), catalogue(line), np.c_[xy[:8], xy[:8]]),          # collinear stars
        )
        for left, right, controls in cases:
            self.assertEqual(match_stars(left, right, controls).shape, (0, 4))

    def test_prefetch_uses_workers_and_falls_back_when_the_pool_fails(self):
        from meteor_align.parallel_stars import PoolFailed
        empty = StarCatalogue(np.empty((0, 2)), np.empty(0, bool), np.empty(0, bool))
        finder = FaintStarMatcher(Mock(paths=['a', 'b']))
        with patch('meteor_align.parallel_stars.detect_catalogues') as detect:
            finder.prefetch([0, 1], 1)
            detect.assert_not_called()
            detect.side_effect = PoolFailed('no workers')
            with self.assertLogs('meteor_align.panorama_faint_stars', 'WARNING'):
                finder.prefetch([0, 1], 2)
            self.assertEqual((finder.catalogues, finder.stats['faint_star_pool_error']), ({}, 'no workers'))
            detect.side_effect = None
            detect.return_value = {0: empty, 1: empty}
            finder.prefetch([1, 0, 1], 2)
        self.assertEqual(sorted(finder.catalogues), [0, 1])
        self.assertEqual(finder.stats['faint_star_frames'], 2)

    def test_isolated_high_leverage_match_has_no_local_geometric_support(self):
        cluster = np.random.default_rng(621).uniform([50, 50], [600, 500], (26, 2))
        source = np.vstack((cluster, [5450, 3400]))
        target = source + [19., -16.]
        target[-1] += [.86, 1.22]
        flags = np.zeros(len(source), bool)
        anchors = cluster[[0, 3, 12, 23, 17, 19]]
        verified = match_stars(StarCatalogue(source, flags, flags), StarCatalogue(target, flags, flags),
                               np.c_[anchors, anchors + [19., -16.]])
        self.assertGreaterEqual(len(verified), 8)
        self.assertFalse((verified[:, 0] > 600).any())

    def test_spatial_sample_retains_locally_verified_low_snr_stars(self):
        xy = np.random.default_rng(407).uniform([0, 0], [1024, 1024], (120, 2))
        low_snr = np.arange(len(xy)) % 4 == 0
        flags = np.zeros(len(xy), bool)
        left = StarCatalogue(xy, flags, low_snr)
        right = StarCatalogue(xy + self.shift, flags, flags)
        anchors = np.c_[xy[:12], xy[:12] + self.shift]
        controls = match_stars(left, right, anchors)
        self.assertEqual(len(controls), 24)
        left_index = cKDTree(xy).query(controls[:, :2])[1]
        self.assertGreaterEqual(low_snr[left_index].sum(), 6)
        np.testing.assert_allclose(controls[:, 2:] - controls[:, :2], np.tile(self.shift, (24, 1)))
