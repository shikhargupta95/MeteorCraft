"""The stitch solve sends frames to worker processes once the external chart is verified."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from meteor_align import (external_panorama, groups, meteor_detect, parallel_align, performance, project as project_files,
                          stitch_meteor)
from meteorcraft_ui.application import relative_tools


class ParallelExternalSolveTests(unittest.TestCase):
    def run_solve(self, folder, saved_chart, camera_chart=False, streakless=(), drawn=(), pool_clear=(), marked=(), force=None):
        folder = Path(folder)
        image = folder / "base.tif"
        image.write_bytes(b"base")
        paths = {name: folder / f"{name}.tif" for name in ("a", "b", "c", "d")}
        for path in paths.values():
            path.write_bytes(b"frame")
        chart = dict(kind=0, center=[99.5, 74.5], scale=100., size=[200, 150])
        record = dict(flavor="external", image=str(image), image_signature=project_files.signature(image))
        if saved_chart:
            record["external_chart"] = chart
        project = dict(reference=str(image), meteorcraft_ui={"selected_reference": record},
                       sources=[dict(id=name, path=str(path), polygons=[[[0, 0], [1, 0], [1, 1]]] if name in drawn else [])
                                for name, path in paths.items()])
        backend = SimpleNamespace(project=project_files, groups=groups, enabled=lambda *_: True)
        metrics = {"holdout_stars": 5, "holdout_p95_px": .5}
        pooled = []
        self.skippable = {}

        def align(jobs, processes, check, done):
            pooled.extend(job[0] for job in jobs)
            self.skippable = {job[0]: job[3] for job in jobs}
            done(len(jobs))
            return {"b": (({"chart": chart}, metrics, [dict(id="pooled")]), None),
                    "c": (None, "too few shared stars"),  # "d" missing: the loop solves it serially
                    **{name: ({"no_candidates": dict(signature=[name], version="v")}, None) for name in pool_clear}}

        def detect(path):
            name = Path(path).stem
            return dict(candidates=[] if name in streakless else [dict(id="streak")], input_signature=[name])

        with (patch.object(relative_tools, "RelativeBackend", return_value=backend),
              patch.object(external_panorama, "verified_chart", side_effect=lambda r: r.get("external_chart")),
              patch.object(external_panorama, "camera_chart", return_value=chart if camera_chart else None),
              patch.object(external_panorama, "solve", return_value=({"chart": chart}, metrics, chart)) as serial,
              patch.object(stitch_meteor, "locate_candidates", return_value=[dict(id="serial")]) as locate,
              patch.object(meteor_detect, "detect", side_effect=detect),
              patch.object(meteor_detect, "is_clear", side_effect=lambda source: source["id"] in marked),
              patch.object(performance, "workers", return_value=4),
              patch.object(parallel_align, "align", side_effect=align)):
            updated, _, outcomes = relative_tools.solve(SimpleNamespace(_backend=backend), (None, None, project),
                                                        None, lambda: False, force=force)
        sources = {row["id"]: row for row in updated["sources"]}
        return sources, outcomes, pooled, [call.args[0] for call in serial.call_args_list], locate.call_count, paths

    def test_saved_chart_sends_every_pending_frame_to_the_pool(self):
        with TemporaryDirectory() as folder:
            sources, outcomes, pooled, serial, located, paths = self.run_solve(folder, saved_chart=True)
        self.assertEqual(pooled, ["a", "b", "c", "d"])
        # "a" and "d" got no pool result and were solved in the loop; "b" kept its pooled candidates.
        self.assertEqual(serial, [str(paths["a"]), str(paths["d"])])
        self.assertEqual(located, 2)
        self.assertEqual([c["id"] for c in sources["b"]["stitch_alignment"]["candidates"]], ["pooled"])
        self.assertEqual(sources["c"]["error"], "too few shared stars")
        self.assertNotIn("stitch_alignment", sources["c"])
        self.assertEqual([name for name, _ in outcomes], ["a", "b", "c", "d"])

    def test_a_frame_with_no_streaks_is_marked_instead_of_aligned(self):
        with TemporaryDirectory() as folder:
            sources, outcomes, pooled, serial, located, paths = self.run_solve(
                folder, saved_chart=True, streakless=("d",), pool_clear=("a",))
        self.assertEqual(serial, [])  # "a" was cleared by the pool, "d" by the detector before any solve
        self.assertEqual(sources["a"]["no_candidates"], dict(signature=["a"], version="v"))
        self.assertEqual(sources["d"]["no_candidates"], dict(signature=["d"], version=meteor_detect.VERSION))
        for name in "ad":
            self.assertNotIn("stitch_alignment", sources[name])
            self.assertNotIn("error", sources[name])
        self.assertEqual(dict(outcomes)["d"], "无流星候选 · 无需对齐")
        self.assertEqual([c["id"] for c in sources["b"]["stitch_alignment"]["candidates"]], ["pooled"])

    def test_a_marked_frame_stays_out_of_the_pool_unless_forced(self):
        with TemporaryDirectory() as folder:
            sources, _, pooled, serial, _, paths = self.run_solve(folder, True, marked=("d",))
        self.assertEqual((pooled, serial), (["a", "b", "c"], [str(paths["a"])]))  # no solve for "d", as in the loop
        self.assertNotIn("stitch_alignment", sources["d"])
        with TemporaryDirectory() as folder:
            sources, _, pooled, serial, _, paths = self.run_solve(folder, True, marked=("d",), force="d")
        self.assertEqual(pooled, ["a", "b", "c", "d"])
        self.assertEqual(self.skippable["d"], False)
        self.assertNotIn("no_candidates", sources["d"])

    def test_a_frame_the_user_drew_on_is_always_aligned(self):
        with TemporaryDirectory() as folder:
            with patch.object(relative_tools, "_detect_for_stitch", return_value=[]):  # the drawn selection is not under test
                sources, _, _, serial, _, paths = self.run_solve(folder, True, streakless=("a", "d"), drawn=("d",))
        self.assertEqual(self.skippable, dict(a=True, b=True, c=True, d=False))
        self.assertEqual(serial, [str(paths["d"])])  # "a" is marked in the loop, the drawn "d" is solved
        self.assertIn("no_candidates", sources["a"])
        self.assertNotIn("no_candidates", sources["d"])

    def test_first_frame_settles_the_chart_before_the_pool_starts(self):
        with TemporaryDirectory() as folder:
            sources, outcomes, pooled, serial, located, paths = self.run_solve(folder, saved_chart=False)
        self.assertEqual(pooled, ["b", "c", "d"])
        self.assertEqual(serial, [str(paths["a"]), str(paths["d"])])
        self.assertEqual([c["id"] for c in sources["a"]["stitch_alignment"]["candidates"]], ["serial"])
        self.assertEqual([c["id"] for c in sources["b"]["stitch_alignment"]["candidates"]], ["pooled"])

    def test_a_shared_camera_lens_chart_is_saved_before_any_frame_is_solved(self):
        with TemporaryDirectory() as folder:
            sources, outcomes, pooled, serial, located, paths = self.run_solve(folder, False, camera_chart=True)
        self.assertEqual(pooled, ["a", "b", "c", "d"])


if __name__ == "__main__":
    unittest.main()
