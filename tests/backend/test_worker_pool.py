"""Crashed workers are replaced, finished jobs are kept, and the app never does the crashing work itself."""
import faulthandler
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from meteor_align import cores, worker_pool

FAST, SLOW = 0x1, 0x2  # any two processors: which one a worker sits on tells which plan step ran it


def start():
    faulthandler.disable()


def note(folder, key):
    with open(Path(folder) / f"{key}.log", "a") as stream:
        stream.write(f"{cores.affinity()} {os.getpid()}\n")


def ran(folder, key):
    path = Path(folder) / f"{key}.log"
    return [int(line.split()[0]) for line in path.read_text().splitlines()] if path.exists() else []


def work(folder, key, crashes=0, only_fast=False):
    """Return the key; end in a native fault the first `crashes` times (or always on the fast core)."""
    note(folder, key)
    if len(ran(folder, key)) <= crashes or (only_fast and cores.affinity() == FAST):
        faulthandler._sigsegv()
    return key * 10


def wrong(folder, key):
    note(folder, key)
    if cores.affinity() == FAST:
        raise TypeError("'function' object is not iterable")
    return key * 10


def refused(folder, key):
    note(folder, key)
    return None if cores.affinity() == FAST or key == 1 else key * 10


@unittest.skipUnless(os.name == "nt" and (os.cpu_count() or 1) > 1, "Windows with two processors")
class WorkerPoolTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="worker-pool-")
        self.addCleanup(temp.cleanup)
        self.folder = temp.name
        for target in (patch.object(cores, "layout", return_value=(FAST, SLOW)),
                       patch.object(cores, "mode", side_effect=lambda: self.mode), patch.object(cores, "fallbacks", 0)):
            target.start()
            self.addCleanup(target.stop)
        self.mode = "split"

    def run_jobs(self, function, count, processes=2, extra=lambda key: (), **options):
        return worker_pool.run([(k, function, (self.folder, k, *extra(k))) for k in range(count)], processes, start, **options)

    def test_a_crashed_worker_is_replaced_and_finished_jobs_are_kept(self):
        seen = []
        with self.assertLogs("meteor_align.worker_pool", "WARNING"):
            result = self.run_jobs(work, 6, processes=1, extra=lambda k: (1,) if k == 3 else (), done=seen.append)
        self.assertEqual(result, {k: k * 10 for k in range(6)})
        self.assertEqual([len(ran(self.folder, k)) for k in range(6)], [1, 1, 1, 2, 1, 1])
        self.assertEqual({mask for k in range(6) for mask in ran(self.folder, k)}, {FAST})
        self.assertEqual((seen[-1], cores.fallbacks), (6, 0))

    def test_exhausted_retries_finish_on_the_efficiency_cores(self):
        with self.assertLogs("meteor_align.worker_pool", "WARNING"):
            result = self.run_jobs(work, 2, processes=1, extra=lambda k: (0, k == 1))
        self.assertEqual(result, {0: 0, 1: 10})
        self.assertEqual(ran(self.folder, 1), [FAST] * (1 + cores.RETRIES) + [SLOW])
        self.assertEqual(cores.fallbacks, 1)

    def test_work_that_always_crashes_is_reported_not_moved_into_the_app(self):
        with self.assertLogs("meteor_align.worker_pool", "WARNING"), self.assertRaises(worker_pool.WorkersCrashed):
            self.run_jobs(work, 1, extra=lambda k: (99,))
        self.assertEqual(ran(self.folder, 0), [FAST] * (1 + cores.RETRIES) + [SLOW] * 2)
        self.assertNotIsInstance(worker_pool.WorkersCrashed(), worker_pool.PoolFailed)

    def test_an_error_or_refusal_on_a_fast_core_is_checked_on_an_efficiency_core(self):
        with self.assertLogs("meteor_align.worker_pool", "WARNING"):
            self.assertEqual(self.run_jobs(wrong, 1), {0: 0})
        self.assertEqual(ran(self.folder, 0), [FAST, SLOW])
        with tempfile.TemporaryDirectory() as self.folder, self.assertLogs("meteor_align.worker_pool", "WARNING"):
            self.assertEqual(self.run_jobs(refused, 3, suspect=lambda value: value is None), {0: 0, 1: None, 2: 20})
            self.assertEqual(ran(self.folder, 1), [FAST, SLOW])

    def test_efficiency_mode_and_one_core_type_never_use_the_fast_mask(self):
        self.mode = "efficiency"
        self.assertEqual(self.run_jobs(work, 2), {0: 0, 1: 10})
        self.assertEqual({m for k in (0, 1) for m in ran(self.folder, k)}, {SLOW})
        self.mode = "all"
        self.assertEqual({mask for mask, _ in cores.attempts()}, {None})

    def test_cancel_during_a_retry_is_raised_unwrapped(self):
        def check():
            if len(ran(self.folder, 0)) >= 2:
                raise InterruptedError("cancelled")
        with self.assertLogs("meteor_align.worker_pool", "WARNING"), self.assertRaises(InterruptedError):
            self.run_jobs(work, 1, extra=lambda k: (99,), check=check)

    def test_no_processes_at_all_lets_the_caller_go_serial(self):
        with patch.object(worker_pool, "ProcessPoolExecutor", side_effect=OSError("refused")), \
                self.assertRaises(worker_pool.PoolFailed):
            self.run_jobs(work, 2)
        self.assertEqual(ran(self.folder, 0), [])


class CoreLayoutTests(unittest.TestCase):
    def setUp(self):
        cores.layout.cache_clear()
        self.addCleanup(cores.layout.cache_clear)

    def test_only_pcs_with_enough_efficiency_cores_are_split(self):
        for found, want in (([(1, 0, 0x3), (1, 0, 0xc), (0, 0, 0xff0)], (0xf, 0xff0)),
                            ([(0, 0, 0x3), (0, 0, 0xc)], None),       # one core type
                            ([(1, 0, 0x3), (0, 0, 0xc)], None),       # two efficiency cores
                            ([(1, 0, 0x3), (0, 1, 0xff0)], None)):    # more than one processor group
            cores.layout.cache_clear()
            with self.subTest(found=found), patch.object(cores, "_core_classes", return_value=found):
                self.assertEqual(cores.layout(), want if os.name == "nt" else None)

    @unittest.skipUnless(os.name == "nt", "Windows")
    def test_this_pc_reads_without_error_and_covers_whole_masks(self):
        self.assertTrue(cores._core_classes())
        if cores.layout():
            fast, slow = cores.layout()
            self.assertFalse(fast & slow)


if __name__ == "__main__":
    unittest.main()
