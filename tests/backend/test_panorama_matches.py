"""Matching helpers: rejection of weak evidence, overlap probing and the cleanup fallbacks."""
import unittest
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from meteor_align import panorama_matches as matches


def check():
    pass


def textured(seed=1, shape=(200, 200)):
    noise = np.random.default_rng(seed).random(shape).astype(np.float32)
    return (cv2.GaussianBlur(noise, (0, 0), 2.5) * 40000).astype(np.float32)


def features(xy, seed=0):
    descriptors = np.random.default_rng(seed).random((len(xy), 128)).astype(np.float32)
    return matches._ProxyFeatures(np.float32(xy), descriptors, np.ones(2))


class Tree:
    """knnSearch stand-in: feature i matches feature i with the given squared distance ratio."""

    def __init__(self, scores):
        self.scores = np.asarray(scores, float)

    def knnSearch(self, descriptors, k, params):
        n = len(descriptors)
        indices = np.c_[np.arange(n), (np.arange(n) + 1) % n]
        return indices, np.c_[self.scores[:n], np.ones(n)]


class CandidateTests(unittest.TestCase):
    def candidate(self, left, right, scores, minimum=8):
        return matches._candidate([left, right], (0, 1), Tree(scores), .8, 24, minimum)

    def test_evidence_must_be_plentiful_consistent_and_spread_out(self):
        grid = [(x * 120, y * 120) for x in range(5) for y in range(5)]
        good = features(grid)
        found = self.candidate(good, features(np.add(grid, 7)), np.full(25, .1))
        self.assertEqual(found.shape[1], 4)
        np.testing.assert_allclose(found[:, 2:] - found[:, :2], 7, atol=.01)
        self.assertIsNone(self.candidate(None, good, []))
        self.assertIsNone(self.candidate(good, features(grid[:1]), np.full(25, .1)))
        self.assertIsNone(self.candidate(good, good, np.full(25, .99)))
        line = [(i * 30, i * 30) for i in range(25)]
        self.assertIsNone(self.candidate(features(line), features(line), np.full(25, .1)))
        cluster = [(5 + 3 * x, 5 + 3 * y) for x in range(5) for y in range(5)]
        self.assertIsNone(self.candidate(features(cluster), features(cluster), np.full(25, .1)))
        # One textured cell may supply only three points.
        one_cell = [(x * 36, y * 36) for x in range(4) for y in range(4)]
        self.assertIsNone(self.candidate(features(one_cell), features(one_cell), np.full(16, .1)))

    def test_blank_proxies_give_no_features(self):
        sift = cv2.SIFT_create()
        self.assertIsNone(matches._tile_features(np.zeros((100, 100), np.uint8), sift, check))

    def test_affine_needs_neighbours(self):
        self.assertIsNone(matches._affine(np.zeros((3, 4)), 0))


class CorrelationTests(unittest.TestCase):
    def setUp(self):
        self.image = textured()
        axis = np.arange(-19, 20, dtype=np.float32)
        self.grid = np.meshgrid(axis, axis)

    def correlate(self, dst, point, smooth=False, grid=None):
        return matches._correlate((self.image, dst), np.float64(point), np.eye(2), grid or self.grid, smooth)

    def test_finds_a_small_shift_and_rejects_unrelated_or_outside_windows(self):
        shifted = np.roll(self.image, (2, 3), (0, 1))
        found = self.correlate(shifted, [100, 100, 100, 100])
        np.testing.assert_allclose(found[2:], [103, 102], atol=.3)
        self.assertIsNone(self.correlate(textured(9), [100, 100, 100, 100]))
        self.assertIsNone(self.correlate(shifted, [100, 100, 5, 100]))
        self.assertIsNone(self.correlate(shifted, [5, 100, 100, 100]))
        self.assertIsNone(matches._native_patch(self.image, (199, 199), 25))

    def test_weak_match_uses_descriptors_near_the_prediction_only_inside_the_frame(self):
        shifted = np.roll(self.image, (2, 3), (0, 1))
        sift, matcher = cv2.SIFT_create(contrastThreshold=.012), cv2.BFMatcher()
        point = np.array([100., 100, 103, 102])
        found = matches._weak_match((self.image, shifted), point, np.eye(2), sift, matcher, self.grid)
        np.testing.assert_allclose(found[2:] - found[:2], [3, 2], atol=1.)
        self.assertIsNone(matches._weak_match((self.image, shifted), np.array([10., 100, 100, 100]),
                                              np.eye(2), sift, matcher, self.grid))


class OverlapTests(unittest.TestCase):
    def setUp(self):
        self.sizes = np.full((3, 2), 1000.)

    def weak_pairs(self, refined, samples):
        with patch.object(matches, "_rough_input", return_value=Path("probe.pto")), \
                patch.object(matches, "_overlap_samples", side_effect=samples) as overlap:
            result = matches._weak_pairs(None, Path("project.pto"), 3, refined, self.sizes, check)
        return result, overlap

    def test_without_matches_every_pair_is_weak(self):
        (weak, plausible, models), overlap = self.weak_pairs({}, None)
        self.assertEqual(weak, set(combinations(range(3), 2)))
        self.assertEqual((plausible, models), ([], {}))
        overlap.assert_not_called()

    def test_failing_both_overlap_probes_keeps_the_weak_set_only(self):
        refined = {(0, 1): np.zeros((9, 4))}
        (weak, plausible, models), overlap = self.weak_pairs(refined, ValueError("no solve"))
        self.assertEqual(overlap.call_count, 2)
        self.assertEqual(weak, {(0, 2), (1, 2)})
        self.assertEqual((plausible, models), ([], {}))

    def test_overlapping_frames_become_plausible_pairs_with_predicted_points(self):
        grid = matches._overlap_grid(self.sizes)
        samples = np.stack([np.stack([grid[i], grid[i]]) for i in range(3)])
        samples[2, :] = -1  # the third frame sees neither of the others
        (_, plausible, models), _ = self.weak_pairs({(0, 1): np.zeros((5, 4))}, [samples])
        self.assertEqual([pair for _, pair in plausible], [(0, 1)])
        self.assertIn((0, 1), models)
        np.testing.assert_array_equal(models[0, 1][:, :2], models[0, 1][:, 2:])

    def test_reduced_probe_must_project_every_photograph(self):
        native = Mock(folder=Path("."))
        native.transform.return_value = np.full((75, 2), -1.)
        with self.assertRaisesRegex(ValueError, "未覆盖全部照片"):
            matches._overlap_samples(native, Path("p.pto"), self.sizes, reduced=True)


class SupplementTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def test_weak_links_are_searched_on_the_originals_and_failures_skipped(self):
        rows = [b"c n0 N1 x%d y%d X%d Y%d t0" % (i, i, i, i) for i in range(6)]

        def run(stage, executable, *args):
            if stage == "supplement_original":
                if "supplement-0-1" in str(args[-1]):
                    raise ValueError("cpfind failed")
                args[-2].write_bytes(b"\n".join(rows))

        native = Mock(folder=self.folder, run=run)
        controls = {(2, 3): [0] * 7}
        plausible = [(20, (0, 1)), (20, (1, 2)), (7, (0, 2)), (20, (2, 3))]
        matches._supplement_originals(native, ["a", "b", "c", "d"], plausible, controls, check, lambda _: None)
        self.assertEqual(sorted(controls), [(1, 2), (2, 3)])
        self.assertEqual(len(controls[1, 2]), 6)

    def test_sky_seeds_keep_points_that_both_masks_call_sky(self):
        points = np.arange(12.).reshape(3, 4)
        geometry = SimpleNamespace(_probabilities=lambda index, xy: np.array([.9, .1, .9]))
        np.testing.assert_array_equal(matches._sky_seeds(geometry, (0, 1), points), points[[0, 2]])
        np.testing.assert_array_equal(matches._sky_seeds(None, (0, 1), points), points)
        self.assertEqual(len(matches._sky_seeds(geometry, (0, 1), ())), 0)

    def test_faint_stars_only_extend_weak_pairs_with_new_points(self):
        seeds = [[i * 10., i * 10., i * 10., i * 10.] for i in range(6)]
        fresh = [[500. + i, 500., 500., 500.] for i in range(5)]
        controls = {(0, 1): [list(seeds[0])], (1, 2): [[1.] * 4] * 20}
        models = {(0, 1): seeds, (0, 2): seeds[:2], (2, 3): seeds}
        matcher = Mock(stats=dict(faint=1))
        matcher.match.side_effect = lambda pair, points: [seeds[0], *fresh] if pair == (0, 1) else []
        timings, messages = {}, []
        with patch("meteor_align.panorama_faint_stars.FaintStarMatcher", return_value=matcher), \
                patch("meteor_align.performance.star_processes", return_value=2):
            evidence = matches._supplement_stars(None, models, controls, None, check, messages.append, timings)
        self.assertEqual(list(evidence), [(0, 1)])
        self.assertEqual(len(evidence[0, 1]), 5)  # the seed already present is not counted twice
        self.assertEqual(len(controls[0, 1]), 6)
        self.assertEqual(timings, dict(faint=1, faint_star_controls_added=5))
        matcher.prefetch.assert_called_once_with({0, 1, 2, 3}, 2)
        self.assertIn("在原片上检测暗星 · 2 个进程", messages)


class CleanupFallbackTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.project = Path(temp.name) / "p.pto"
        self.project.write_bytes(b"original")
        self.rows = [b"p f2", b'i w100 h100 n"a"', b'i w100 h100 n"b"']
        self.native = Mock(folder=Path(temp.name))

    def finish(self, validate, geometry):
        job = Mock()
        job.result.side_effect = geometry
        controls = {(0, 1): [[1., 2, 3, 4]] * 5}
        with patch.object(matches, "_weak_pairs", return_value=(set(), [], {})), \
                patch.object(matches, "_candidate_groups", return_value={}), \
                patch.object(matches, "_refine", return_value=[]), \
                patch.object(matches, "_supplement_stars", return_value={}), \
                patch.object(matches, "_supplement_originals"):
            return matches._finish_matches(self.native, ["a", "b"], self.project, lambda _: None, validate, check,
                                           b"initial", self.rows, None, [], [(0, 1)], controls, job, None)

    def test_unusable_geometry_falls_back_to_cleaning_the_refined_controls(self):
        result = self.finish(Mock(), ValueError("no sky"))
        self.assertIsNone(result.geometry)
        self.assertEqual(self.native.run.call_args.args[:2], ("clean", "cpclean"))
        self.assertIn(b"c n0 N1", self.project.read_bytes())

    def test_disconnected_result_restores_the_starting_project(self):
        for validate in (Mock(side_effect=ValueError), Mock(side_effect=[None, ValueError])):
            self.assertIsNone(self.finish(validate, ValueError("no sky")))
            self.assertEqual(self.project.read_bytes(), b"initial")

    def test_accepted_geometry_is_returned_with_its_selection(self):
        geometry = Mock()
        geometry.select.return_value = {(0, 1): [[9., 9, 9, 9]] * 5}
        result = self.finish(Mock(), [geometry])
        self.assertIs(result.geometry, geometry)
        self.assertIn(b"x9.00000", self.project.read_bytes())
        self.native.run.assert_not_called()


if __name__ == "__main__":
    unittest.main()
