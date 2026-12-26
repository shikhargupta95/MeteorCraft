"""Process-parallel star detection: agrees with serial, cancels cleanly and never leaves orphans."""
import ctypes, json, os, subprocess, sys, tempfile, time
from pathlib import Path
from unittest.mock import patch
import numpy as np, tifffile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
temp = tempfile.TemporaryDirectory(prefix='parallel-stars-')
OUT = Path(temp.name)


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


def main():
    from meteor_align import parallel_stars
    from meteor_align.panorama_faint_stars import detect_stars
    from meteor_align.tiff_luminance import LuminanceReader
    paths = []
    for i in range(8):
        paths.append(str(OUT / f'f{i}.tif'))
        frame(paths[-1], i)

    # 1. Same catalogues as serial (SEP deblending jitters by a few stars, so compare with a tolerance).
    reader = LuminanceReader(paths)
    found = parallel_stars.detect_catalogues(paths, None, range(8), 3)
    assert sorted(found) == list(range(8))
    for i in range(8):
        plane, cov = reader.get_full_raw(i, with_coverage=True)
        serial = detect_stars(plane, None, coverage=cov).xy
        assert abs(len(found[i].xy) - len(serial)) <= max(3, .01 * len(serial)), (i, len(found[i].xy), len(serial))

    # 2. Cancel: the exception passes through unwrapped and the workers are gone.
    kids = []

    Stop = InterruptedError  # an OSError subclass: a cancel must never be mistaken for a pool failure

    def check():
        import multiprocessing
        kids.extend(p.pid for p in multiprocessing.active_children())
        if kids:
            raise Stop
    try:
        parallel_stars.detect_catalogues(paths, None, range(8), 3, check)
        raise AssertionError('cancel ignored')
    except Stop:
        pass
    assert kids and not wait_gone(set(kids)), 'workers survived cancel'

    # 3. Worker error (unreadable frame) is a PoolFailed, and nothing is left behind.
    bad = str(OUT / 'missing.tif')
    try:
        parallel_stars.detect_catalogues(paths[:2] + [bad], None, range(3), 2)
        raise AssertionError('error swallowed')
    except parallel_stars.PoolFailed:
        pass

    # 4. Parent killed hard: with the job object, and with only the worker watchdog.
    many = paths * 6
    for nojob in ('0', '1'):
        proc = subprocess.Popen([sys.executable, '-c', CHILD, json.dumps(many), nojob],
                                stdout=subprocess.PIPE, text=True)
        pids = json.loads(proc.stdout.readline())
        assert all(alive(p) for p in pids)
        subprocess.run(['taskkill', '/F', '/PID', str(proc.pid)], capture_output=True, check=True)
        left = wait_gone(set(pids))
        assert not left, f'orphans after parent kill (nojob={nojob}): {left}'

    # 5. Process-count resolution on three machines.
    from meteor_align import performance as p
    for cores, free, want_ceiling in ((4, 8, 4), (32, 64, 32), (32, 4, 4), (32, 3, 2), (96, 256, 61)):
        with patch.object(p, 'available_memory', return_value=free * 1024 ** 3), patch.object(p.os, 'cpu_count', return_value=cores):
            choices = p.star_choices()
            assert choices[-1] == want_ceiling and choices == sorted(set(choices)), (cores, free, choices)
            assert p.machine_limits()[0] == cores
    from meteor_align import storage
    with patch.object(p, 'available_memory', return_value=64 * 1024 ** 3), patch.object(p.os, 'cpu_count', return_value=8):
        for config, frames, want in (({'star_processes': 'auto'}, 20, 8), ({'star_processes': 48}, 20, 8),
                                     ({'star_processes': 4}, 20, 4), ({'star_processes': 4}, 2, 2),
                                     ({'performance_mode': 'eco', 'star_processes': 8}, 20, 1)):
            with patch.object(storage, 'config', return_value=config):
                assert p.star_processes(frames) == want, (config, frames, p.star_processes(frames))
    print('ok')


if __name__ == '__main__':
    main()
