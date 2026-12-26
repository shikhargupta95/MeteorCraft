"""Faster meteor render paths must give the bits of the plain ones."""
import threading
import unittest
from unittest.mock import patch

import cv2
import numpy as np

from meteor_align import performance, stitch_meteor_layer as layer

NEVER = lambda: False


def model(kind, focal=180, size=(320, 240), **chart):
    chart = dict(dict(kind=kind, center=[(size[0]-1)/2, (size[1]-1)/2], scale=180, size=list(size)), **chart)
    return dict(chart=chart, camera=dict(size=[320, 240], focal=focal, params=[0]*8, kind="rectilinear",
                                         orientation=np.eye(3).tolist()))


class OutlineTileTests(unittest.TestCase):
    def setUp(self):
        self.photo = np.random.default_rng(1).integers(9000, 12000, (240, 320, 3)).astype(np.uint16)
        for x in range(30, 290):
            y = int(30 + (x-30)*.7)
            self.photo[y-1:y+2, x] = 45000
        self.diagonal = [[28, 22], [296, 210], [288, 222], [20, 34]]

    def sample(self, scene, size, skip=True):
        inverse, tiles = layer._inverse, []
        def counted(points, *args, **kwargs):
            if len(points) > 1000:  # a supersampled output tile, not the probe batch
                tiles.append(len(points))
            return inverse(points, *args, **kwargs)
        signal = np.zeros((size[1], size[0], 4), np.float32)
        plain = {} if skip else dict(new=lambda found, *a: list(found))
        with patch.object(layer, "_inverse", counted), \
                patch.object(layer, "_outline_tiles", **(plain or dict(wraps=layer._outline_tiles))):
            for area, alpha, flux in layer._resample(self.diagonal, self.photo, scene, None, None, False,
                                                     size, NEVER):
                signal[area] = np.dstack((alpha, flux))
        return signal, len(tiles)

    def assert_same(self, scene, size=(320, 240)):
        fast, few = self.sample(scene, size)
        full, every = self.sample(scene, size, skip=False)
        np.testing.assert_array_equal(fast, full)
        self.assertGreater(full[..., 0].sum(), 100)
        self.assertLess(few, every)
        return few, every

    def test_diagonal_trail_samples_only_tiles_near_it(self):
        few, every = self.assert_same(model(0))
        self.assertLess(few, .7*every)

    def test_outline_clipped_by_the_canvas(self):
        self.assert_same(model(0, size=(200, 240)), (200, 240))

    def test_outline_across_the_wrap_seam(self):
        width = int(round(2*np.pi*180))
        scene = model(2, size=(width, 240), center=[0, 119.5])
        signal, _ = self.sample(scene, (width, 240))
        self.assertTrue(signal[:, :20].any() and signal[:, -20:].any())
        self.assert_same(scene, (width, 240))

    def test_outline_partly_past_the_base_lens_range(self):
        scene = model(0, focal=120, size=(240, 180), distortion=[0, -.18])  # wider source than the base lens
        self.assertFalse(np.isfinite(layer.forward(np.asarray(self.diagonal, float), scene)).all())
        self.assert_same(scene, (240, 180))

    def test_failed_probe_keeps_every_tile(self):
        tiles = [(0, 0, 48, 24), (48, 0, 48, 24)]
        with patch.object(layer, "_inverse", side_effect=ValueError("singular")):
            self.assertEqual(layer._outline_tiles(tiles, None, None, None, None, None), tiles)
        self.assertEqual(layer._outline_tiles([], None, None, None, None, None), [])

class TileThreadTests(unittest.TestCase):
    def test_threads_give_the_serial_tiles_in_the_same_order(self):
        case = OutlineTileTests("setUp")
        case.setUp()

        def tiles(workers):
            with patch.object(performance, "workers", return_value=workers):
                return list(layer._resample(case.diagonal, case.photo, model(0), None, None, False,
                                            (320, 240), NEVER))

        serial, threaded = tiles(1), tiles(4)
        self.assertEqual([t[0] for t in serial], [t[0] for t in threaded])
        for one, other in zip(serial, threaded):
            np.testing.assert_array_equal(one[1], other[1])
            np.testing.assert_array_equal(one[2], other[2])

    def test_overlapping_pools_restore_opencv_threads(self):
        before = cv2.getNumThreads()
        self.addCleanup(cv2.setNumThreads, before)
        cv2.setNumThreads(3)
        with patch.object(performance, "workers", return_value=2):
            first, second = (performance.ordered_map(abs, range(8)) for _ in range(2))
            next(first), next(second)
            list(first)  # the pool that started first also finishes first
            self.assertEqual(cv2.getNumThreads(), 1)
            list(second)
        self.assertEqual(cv2.getNumThreads(), 3)

    def test_cancel_is_polled_on_the_calling_thread_and_stops_the_render(self):
        case = OutlineTileTests("setUp")
        case.setUp()
        callers = []

        def cancelled():
            callers.append(threading.current_thread())
            return len(callers) > 5

        with patch.object(performance, "workers", return_value=4), self.assertRaises(InterruptedError):
            list(layer._resample(case.diagonal, case.photo, model(0), None, None, False, (320, 240), cancelled))
        self.assertEqual(set(callers), {threading.current_thread()})


if __name__ == "__main__":
    unittest.main()
