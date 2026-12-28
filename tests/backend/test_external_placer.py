"""Star registration of a meteor window on an external panorama, including the acceptance gate."""
import unittest

import numpy as np
import cv2

from meteor_align import external_placer as placer

CENTRE = np.array([3000., 2000.])


def sky(seed, n=4000):
    rng = np.random.default_rng(seed)
    return rng.uniform(0, [6000, 4000], (n, 2)), rng.uniform(1, 100, n)


def rough_frame(pano, strength, shift, angle=.04, noise=.6):
    """The same stars as seen through a rough chart: shifted, rotated, with a smooth bend, 30% missing, extras."""
    rng = np.random.default_rng(5)
    keep = rng.random(len(pano)) > .3
    xy, s = pano[keep], strength[keep]
    z = np.exp(1j * angle) * ((xy - CENTRE) @ [1, 1j]) * 1.03
    bend = (xy - CENTRE) ** 2 / 500 ** 2 * [4, -3]
    out = np.c_[z.real, z.imag] + CENTRE + shift + bend + rng.normal(0, noise, xy.shape)
    extra = rng.uniform(CENTRE - 1500, CENTRE + 1500, (300, 2))
    out = np.vstack([out, extra]); s = np.r_[s, rng.uniform(1, 100, 300)]
    return out[np.argsort(-s)]


class StarRegistration(unittest.TestCase):
    def test_recovers_a_large_shift(self):
        pano, strength = sky(1)
        frame = rough_frame(pano, strength, shift=np.array([-150., 90.]))
        found = placer.place(frame, CENTRE, pano, strength)
        self.assertTrue(found.accept, (found.why, found.held_out))
        truth = (pano - CENTRE)[np.hypot(*(pano - CENTRE).T) < 100] + CENTRE
        # a star near the window centre must land on its pano position
        probe = rough_frame(pano, strength, shift=np.array([-150., 90.]))
        moved = found.map(probe)
        d, _ = __import__("scipy.spatial", fromlist=["cKDTree"]).cKDTree(pano).query(moved[np.hypot(*(probe - CENTRE).T) < 200])
        self.assertLess(np.median(d), 2.0)
        self.assertGreater(len(truth), 0)

    def test_rejects_a_different_sky(self):
        pano, strength = sky(1)
        other, other_strength = sky(2)
        frame = rough_frame(other, other_strength, shift=np.array([60., -40.]))
        self.assertFalse(placer.place(frame, CENTRE, pano, strength).accept)

    def test_rejects_a_sparse_panorama(self):
        pano, strength = sky(1, n=40)
        frame = rough_frame(*sky(1, n=40), shift=np.array([20., 20.]))
        found = placer.place(frame, CENTRE, pano, strength)
        self.assertFalse(found.accept)
        self.assertEqual(found.why, "sparse panorama")

    def test_stored_window_reproduces_the_fit_near_the_centre_and_fades_far_away(self):
        pano, strength = sky(1)
        frame = rough_frame(pano, strength, shift=np.array([-150., 90.]))
        found = placer.place(frame, CENTRE, pano, strength)
        windows = [found.window()]
        near = CENTRE + [[0, 0], [300, -200], [-400, 100]]
        np.testing.assert_allclose(near + placer.shift(windows, near), found.map(near), atol=1e-6)
        far = CENTRE + [[1500, 0], [0, -2000]]
        np.testing.assert_allclose(placer.shift(windows, far), 0, atol=1e-9)

    def test_scaled_panorama_gives_the_same_placement(self):
        pano, strength = sky(1)
        frame = rough_frame(pano, strength, shift=np.array([-150., 90.]))
        full = placer.place(frame, CENTRE, pano, strength)
        half = placer.place(frame / 2, CENTRE / 2, pano / 2, strength, scale=.5)
        self.assertTrue(half.accept)
        probe = CENTRE + [[100, 50], [-200, 150]]
        np.testing.assert_allclose(half.map(probe / 2) * 2, full.map(probe), atol=3)

    def test_held_pairs_are_stars_the_fit_never_used(self):
        pano, strength = sky(1)
        frame = rough_frame(pano, strength, shift=np.array([-150., 90.]))
        rows, target, where = placer.place(frame, CENTRE, pano, strength).held_pairs
        self.assertTrue((rows % 4 == 0).all())
        self.assertLess(np.linalg.norm(target - where, axis=1).max(), placer.HOLDOUT_TOL)

    def test_find_stars_orders_by_strength(self):
        image = np.zeros((200, 200), np.uint8)
        for (x, y), v in (((50, 50), 255), ((150, 120), 120)):
            image[y - 1:y + 2, x - 1:x + 2] = v
        xy, strength = placer.find_stars(cv2.GaussianBlur(image, (0, 0), 1.2), 10)
        self.assertEqual(len(xy), 2)
        self.assertLess(np.hypot(*(xy[0] - [50.5, 50.5])), 1.5)
        self.assertGreater(strength[0], strength[1])


if __name__ == "__main__":
    unittest.main()
