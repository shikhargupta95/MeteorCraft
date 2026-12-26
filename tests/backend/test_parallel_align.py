"""Worker-process alignment against an external base: real spawn pool, per-frame failures."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from meteor_align import parallel_align


class ParallelAlignTests(unittest.TestCase):
    def test_each_frame_reports_its_own_failure_through_a_real_pool(self):
        with TemporaryDirectory() as folder:
            record = dict(flavor="external", image=str(Path(folder) / "missing-base.tif"), image_signature=["x"])
            jobs = [(f"frame-{i}", str(Path(folder) / f"frame-{i}.tif"), record) for i in range(3)]
            reported = []
            result = parallel_align.align(jobs, 2, done=reported.append)
        self.assertEqual(set(result), {"frame-0", "frame-1", "frame-2"})
        for value, reason in result.values():
            self.assertIsNone(value)
            self.assertTrue(reason)
        self.assertEqual(reported[-1], 3)

    def test_cancel_is_raised_unwrapped(self):
        record = dict(flavor="external", image="missing-base.tif", image_signature=["x"])

        def check():
            raise InterruptedError("cancelled")

        with self.assertRaises(InterruptedError):
            parallel_align.align([("a", "a.tif", record), ("b", "b.tif", record)], 2, check)


if __name__ == "__main__":
    unittest.main()
