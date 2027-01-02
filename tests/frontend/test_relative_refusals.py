"""Relative-layer quality text and export refusals, and reference-solve quality gates."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from meteorcraft_ui.backend.relative_tools import RelativeBackend, check_dependencies
from meteorcraft_ui.reference_calibration import _verify_quality
from tests.tempcache import cache_root


class RelativeRefusalTests(unittest.TestCase):
    def test_quality_names_how_each_mapping_was_obtained(self):
        manual = dict(calibration={"mode": "manual"},
                      metrics=dict(point_count=9, fit_p95_px=1.25, leave_one_out_max_px=2.5))
        self.assertIn("2.50", RelativeBackend.quality(manual))
        grouped = dict(calibration={"mode": "group_anchor"}, metrics=dict(
            source_to_anchor={}, anchor_to_reference={"fit_p95_px": 3.0}))
        self.assertIn("恒等", RelativeBackend.quality(grouped))
        grouped["metrics"] = dict(source_to_anchor={"paired_stars": 4, "holdout_p95_px": 1.0},
                                  anchor_to_reference={"holdout_p95_px": 4.0})
        self.assertIn("4.00", RelativeBackend.quality(grouped))
        self.assertIn("历史", RelativeBackend.quality({}))
        self.assertIn("恒等", RelativeBackend.quality({"metrics": {"holdout_p95_px": 0}}))
        self.assertIn("5.00", RelativeBackend.quality({"metrics": {"holdout_p95_px": 5, "paired_stars": 8}}))

    def test_degenerate_matrices_are_rejected(self):
        RelativeBackend._check_matrix(np.eye(3), (10, 10))
        horizon = [[1, 0, 0], [0, 1, 0], [-1, 0, 1]]
        for matrix in (np.zeros((3, 3)), np.eye(2), np.full((3, 3), np.nan), horizon):
            with self.subTest(matrix=matrix), self.assertRaises(ValueError):
                RelativeBackend._check_matrix(matrix, (10, 10))

    def test_export_refuses_before_writing_anything(self):
        folder = Path(cache_root())
        backend = RelativeBackend.__new__(RelativeBackend)
        backend.backend = Mock()
        row = ({"id": "a"}, "clipped", "ok")
        cases = (("video", (10, 10), [row], True), ("both", (10, 10), [], True), ("both", (10, 10), [row], False),
                 ("both", (30000, 30000), [row], True))
        for mode, size, rows, allow in cases:
            with self.subTest(mode=mode, size=size, allow=allow), self.assertRaises(ValueError):
                backend.export((size, {}, rows), folder, mode, allow, Mock(), None)
        with patch("shutil.disk_usage", return_value=SimpleNamespace(free=1)), self.assertRaises(ValueError):
            backend.export(((10, 10), {}, [row]), folder, "both", True, Mock(), None)

    def test_outputs_outside_or_unconfirmed_clipping_are_rejected(self):
        RelativeBackend._check_coverage([{"canvas_status": "clipped"}], True)
        for status, allow in (("outside", True), ("clipped", False)):
            with self.subTest(status=status), self.assertRaises(ValueError):
                RelativeBackend._check_coverage([{"canvas_status": status}], allow)

    def test_changed_dependencies_and_cancellation_stop_processing(self):
        with self.assertRaises(ValueError):
            check_dependencies(SimpleNamespace(signature=lambda path: [2]), {"a": [1]})
        backend = RelativeBackend.__new__(RelativeBackend)
        backend.calibration = Mock()
        with self.assertRaises(InterruptedError):
            backend.solve({"sources": [{"id": "a"}]}, ["a"], lambda: True)

    def test_reference_solution_needs_independent_well_spread_stars(self):
        model = SimpleNamespace(image_width_px=100, image_height_px=100, sky_to_pixel_points=lambda sky: sky)
        catalog = SimpleNamespace(nominal_horizontal_fov=lambda settings: 0, WIDE_FOV_DEG=90,
                                  _holdout_failure=lambda metrics, errors: None,
                                  wide_edge_support=lambda pixels, size: (3, 4))

        def pairs(points):
            return [dict(hip=index + 1, pixel=list(point), icrs_deg=list(point), heldout=(index + 1) % 4 == 0)
                    for index, point in enumerate(points)]

        spread = [(5 + 13 * (index % 7), 5 + 11 * (index // 7)) for index in range(56)]
        good = pairs(spread)
        metrics = _verify_quality(catalog, model, {"fit_pairs": good}, {})
        self.assertEqual((metrics["heldout"], metrics["max_px"]), (14, 0.0))
        clustered = [(1 + index % 8 * .5, 1 + index // 8 * .5) for index in range(56)]
        broken = (
            [], [{"hip": 1}], good[:20], pairs([*spread[:-1], spread[0]]), pairs(clustered),
            pairs([*spread[:-1], (500, 5)]),
        )
        for rows in broken:
            with self.subTest(count=len(rows)), self.assertRaises(ValueError):
                _verify_quality(catalog, model, {"fit_pairs": rows}, {})
        catalog.nominal_horizontal_fov = lambda settings: 120
        self.assertEqual(_verify_quality(catalog, model, {"fit_pairs": good}, {})["edge_holdout_quadrants"], 3)
        catalog._holdout_failure = lambda metrics, errors: ValueError("偏差过大")
        with self.assertRaisesRegex(ValueError, "偏差过大"):
            _verify_quality(catalog, model, {"fit_pairs": good}, {})


if __name__ == "__main__":
    unittest.main()
