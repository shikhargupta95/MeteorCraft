"""Worker-process alignment against an external base: real spawn pool, per-frame failures."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from meteor_align import external_panorama, meteor_detect, parallel_align


class ParallelAlignTests(unittest.TestCase):
    def test_each_frame_reports_its_own_failure_through_a_real_pool(self):
        with TemporaryDirectory() as folder:
            record = dict(flavor="external", image=str(Path(folder) / "missing-base.tif"), image_signature=["x"])
            jobs = [(f"frame-{i}", str(Path(folder) / f"frame-{i}.tif"), record) for i in range(3)]
            reported = []
            with self.assertLogs("meteor_align.parallel_align", "INFO") as logs:
                result = parallel_align.align(jobs, 2, done=reported.append)
        self.assertRegex(logs.output[0], r"pool: 2 processes, 3 jobs, \d+\.\ds")
        self.assertEqual(set(result), {"frame-0", "frame-1", "frame-2"})
        for value, reason in result.values():
            self.assertIsNone(value)
            self.assertTrue(reason)
        self.assertEqual(reported[-1], 3)

    def test_a_skippable_frame_without_streaks_is_not_solved(self):
        found = dict(candidates=[], input_signature=["a.tif", 1, 2])
        with patch.object(meteor_detect, "detect", return_value=found), \
                patch.object(external_panorama, "solve", side_effect=ValueError("no fit")) as solve:
            skipped = parallel_align._align("a", "a.tif", {}, True)
            solved = parallel_align._align("a", "a.tif", {}, False)
        self.assertEqual(skipped, ("a", dict(no_candidates=dict(signature=["a.tif", 1, 2], version=meteor_detect.VERSION)), None))
        self.assertEqual(solved, ("a", None, "no fit"))
        self.assertEqual(solve.call_count, 1)

    def test_cancel_is_raised_unwrapped(self):
        record = dict(flavor="external", image="missing-base.tif", image_signature=["x"])

        def check():
            raise InterruptedError("cancelled")

        with self.assertRaises(InterruptedError):
            parallel_align.align([("a", "a.tif", record), ("b", "b.tif", record)], 2, check)

    def test_pool_failure_logs_the_reason_for_going_serial(self):
        with patch.object(parallel_align, "ProcessPoolExecutor", side_effect=OSError("no more processes")), \
                self.assertLogs("meteor_align.parallel_align", "INFO") as logs, \
                self.assertRaises(parallel_align.PoolFailed):
            parallel_align.align([("a", "a.tif", {}), ("b", "b.tif", {})], 2)
        self.assertIn("2 jobs; going serial: no more processes", logs.output[0])


if __name__ == "__main__":
    unittest.main()
