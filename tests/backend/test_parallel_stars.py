"""Process-parallel star detection: agrees with serial, cancels cleanly and never leaves orphans."""
import ctypes, json, os, subprocess, sys, tempfile, time, unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np, tifffile
import multiprocessing

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from meteor_align import parallel_stars, performance, storage
from meteor_align.panorama_faint_stars import detect_stars
from meteor_align.tiff_luminance import LuminanceReader


def frame(path, seed, size=(2400, 3200)):
    rng = np.random.default_rng(seed)
    img = rng.normal(2000, 20, size).astype(np.float32)
    ys, xs = rng.integers(40, size[0] - 40, 400), rng.integers(40, size[1] - 40, 400)
    for y, x in zip(ys, xs):
        img[y - 3:y + 4, x - 3:x + 4] += 3000 * np.exp(-((np.mgrid[-3:4, -3:4] ** 2).sum(0)) / 3.)
    tifffile.imwrite(path, np.dstack([img] * 3).clip(0, 65535).astype(np.uint16), photometric="rgb")


def alive(pid):
    kernel = ctypes.windll.kernel32
    kernel.OpenProcess.restype = ctypes.c_void_p
    kernel.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    handle = kernel.OpenProcess(0x00100000, False, pid)
    if not handle:
        return False
    try:
        return kernel.WaitForSingleObject(handle, 0) == 0x102
    finally:
        kernel.CloseHandle(handle)


def wait_gone(pids, seconds=8):
    end = time.time() + seconds
    while time.time() < end and any(alive(p) for p in pids):
        time.sleep(.2)
    return [p for p in pids if alive(p)]


# Child that runs the pool, prints its worker pids, and keeps going until killed.
CHILD = r'''
import sys, multiprocessing, time, json
sys.path.insert(0, %r)
from unittest.mock import patch
def main(paths, nojob):
    from meteor_align import parallel_stars, desktop_stitch
    if nojob:
        class NoJob:
            def __enter__(self): return None
            def __exit__(self, *a): pass
        desktop_stitch._WindowsJob = NoJob
    said = []
    def check():
        kids = [p.pid for p in multiprocessing.active_children()]
        if kids and not said:
            said.append(1); print(json.dumps(kids), flush=True)
    parallel_stars.detect_catalogues(paths, None, list(range(len(paths))), 4, check)
if __name__ == '__main__':
    main(json.loads(sys.argv[1]), sys.argv[2] == '1')
''' % str(ROOT)


class ParallelStarsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory(prefix='parallel-stars-')
        cls.addClassCleanup(temp.cleanup)
        cls.out = Path(temp.name)
        cls.paths = []
        for i in range(8):
            cls.paths.append(str(cls.out / f'f{i}.tif'))
            frame(cls.paths[-1], i)

    def test_same_catalogues_as_serial(self):
        # SEP deblending jitters by a few stars, so compare with a tolerance.
        reader = LuminanceReader(self.paths)
        found = parallel_stars.detect_catalogues(self.paths, None, range(8), 3)
        self.assertEqual(sorted(found), list(range(8)))
        for i in range(8):
            plane, cov = reader.get_full_raw(i, with_coverage=True)
            serial = detect_stars(plane, None, coverage=cov).xy
            self.assertLessEqual(abs(len(found[i].xy) - len(serial)), max(3, .01 * len(serial)), i)

    def test_cancel_is_unwrapped_and_leaves_no_workers(self):
        kids = []
        Stop = InterruptedError  # an OSError subclass: a cancel must never be mistaken for a pool failure

        def check():
            kids.extend(p.pid for p in multiprocessing.active_children())
            if kids:
                raise Stop
        with self.assertRaises(Stop):
            parallel_stars.detect_catalogues(self.paths, None, range(8), 3, check)
        self.assertTrue(kids)
        self.assertEqual(wait_gone(set(kids)), [], 'workers survived cancel')

    def test_unreadable_frame_is_a_pool_failure(self):
        bad = str(self.out / 'missing.tif')
        with self.assertRaises(parallel_stars.PoolFailed):
            parallel_stars.detect_catalogues(self.paths[:2] + [bad], None, range(3), 2)

    def test_no_orphans_after_the_parent_is_killed(self):
        # With the job object, and with only the worker watchdog.
        for nojob in ('0', '1'):
            with self.subTest(nojob=nojob):
                proc = subprocess.Popen([sys.executable, '-c', CHILD, json.dumps(self.paths * 6), nojob],
                                        stdout=subprocess.PIPE, text=True)
                self.addCleanup(proc.stdout.close)
                self.addCleanup(proc.kill)
                pids = json.loads(proc.stdout.readline())
                self.assertTrue(all(alive(p) for p in pids))
                subprocess.run(['taskkill', '/F', '/PID', str(proc.pid)], capture_output=True, check=True)
                proc.wait()
                self.assertEqual(wait_gone(set(pids)), [], f'orphans after parent kill (nojob={nojob})')

    def test_worker_functions_read_one_frame_and_watch_the_parent(self):
        with patch.object(parallel_stars, '_reader', None), \
             patch.object(parallel_stars.threading, 'Thread') as thread:
            parallel_stars._init(self.paths, os.getpid())
            index, catalogue = parallel_stars._detect(1, None)
        thread.assert_called_once_with(target=parallel_stars._watch, args=(os.getpid(),), daemon=True)
        self.assertEqual(index, 1)
        self.assertGreater(len(catalogue.xy), 100)
        self.assertFalse(parallel_stars._parent_gone(os.getpid())())
        child = subprocess.Popen([sys.executable, '-c', 'pass'])
        child.wait()
        with patch.object(parallel_stars.os, '_exit', side_effect=SystemExit) as leave, \
             self.assertRaises(SystemExit):
            parallel_stars._watch(child.pid)
        leave.assert_called_once_with(1)

    def test_process_count_resolution(self):
        for cores, free, want_ceiling in ((4, 8, 3), (32, 64, 27), (32, 16, 6), (32, 3, 1), (96, 256, 61)):
            with patch.object(performance, 'available_memory', return_value=free * 1024 ** 3), \
                 patch.object(performance.os, 'cpu_count', return_value=cores):
                choices = performance.star_choices()
                self.assertEqual(choices[-1], want_ceiling, (cores, free))
                self.assertEqual(choices, sorted(set(choices)))
                self.assertEqual(performance.machine_limits()[0], cores)
        with patch.object(performance, 'available_memory', return_value=64 * 1024 ** 3), \
             patch.object(performance.os, 'cpu_count', return_value=8):
            for config, frames, want in (({'star_processes': 'auto'}, 20, 8), ({'star_processes': 48}, 20, 8),
                                         ({'star_processes': 4}, 20, 4), ({'star_processes': 4}, 2, 2),
                                         ({'performance_mode': 'eco', 'star_processes': 8}, 20, 1)):
                with patch.object(storage, 'config', return_value=config):
                    self.assertEqual(performance.star_processes(frames), want, (config, frames))


if __name__ == '__main__':
    unittest.main()
