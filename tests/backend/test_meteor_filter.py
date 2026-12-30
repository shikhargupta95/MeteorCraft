"""Candidates that are not meteors: pixel checks on synthetic and cropped frames, motion on the sky."""
import unittest
from pathlib import Path

import cv2
import numpy as np

from meteor_align import meteor_filter as module

DATA = Path(__file__).parent / "data"
# 16-bit crops of 20 mm Geminid frames (max of RGB, stored 8-bit) with the detector's outlines.
SMEAR = [[91.0, 90.9], [188.2, 93.6], [187.7, 110.8], [90.5, 108.2]]
SHORT_METEOR = [[90.5, 172.0], [178.3, 90.3], [190.1, 103.0], [102.3, 184.6]]


def band(first, last, half=8):
    return [[first, 200 - half], [last, 200 - half], [last, 200 + half], [first, 200 + half]]


def sky(seed=0):
    """Noise with short drifting stars, as long as the ones around a real trail."""
    rng = np.random.default_rng(seed)
    image = rng.normal(40, 3, (400, 900)).astype(np.float32)
    for x, y in rng.uniform([0, 0], [900, 400], (90, 2)):
        if abs(y - 200) > 30:
            cv2.line(image, (round(x), round(y)), (round(x) + 4, round(y) + 1), 160., 2, cv2.LINE_AA)
    return image


def rgb(image):
    return np.dstack([(np.clip(image, 0, 255) * 257).astype(np.uint16)] * 3)


def verdict(image, polygon):
    return module.inspect(rgb(image), polygon)


class SmearTests(unittest.TestCase):
    def test_a_row_of_separate_stars_is_a_smear(self):
        image = sky()
        for x, y in zip(range(402, 490, 14), (200, 203, 198, 202, 197, 201, 199)):
            cv2.line(image, (x, y), (x + 4, y + 1), 180., 2, cv2.LINE_AA)
        self.assertTrue(verdict(image, band(400, 492))["smear"])

    def test_a_continuous_trail_is_not_even_across_a_bright_star(self):
        for first, last in ((400, 500), (100, 800)):
            image = sky()
            cv2.line(image, (first, 200), (last, 200), 130., 2, cv2.LINE_AA)
            cv2.circle(image, ((first + last) // 2, 201), 4, 255., -1, cv2.LINE_AA)
            self.assertEqual(verdict(image, band(first, last)), dict(smear=False, blinks=False))

    def test_the_cropped_frames(self):
        for name, polygon, smear in (("star_smear", SMEAR, True), ("short_meteor", SHORT_METEOR, False)):
            image = cv2.imread(str(DATA / f"{name}.png"), cv2.IMREAD_GRAYSCALE)
            self.assertEqual(verdict(image.astype(np.float32), polygon)["smear"], smear, name)

    def test_evenly_spaced_flashes_are_a_blinking_light(self):
        for centres, blinks in (((150, 250, 350, 450, 550), True), ((150, 190, 420, 450, 700), False),
                                ((250, 450), False)):
            image = sky()
            cv2.line(image, (100, 200), (800, 200), 90., 2, cv2.LINE_AA)
            for x in centres:
                cv2.line(image, (x, 200), (x + 10, 200), 230., 3, cv2.LINE_AA)
            self.assertEqual(verdict(image, band(100, 800))["blinks"], blinks, centres)


def along(angle, tilt=0.):
    a, t = np.radians(angle), np.radians(tilt)
    return np.array([np.cos(a) * np.cos(t), np.sin(a) * np.cos(t), np.sin(t)])


def trail(key, start, time, length=2., tilt=0.):
    return dict(id=key, start=along(start, tilt), end=along(start + length, tilt), time=time, exposure=15.)


class MotionTests(unittest.TestCase):
    def test_the_same_object_further_on_in_later_frames(self):
        # 2 degrees in 15 s: a frame 16 s later shows it 2.13 degrees on, one 48 s later 6.4
        found = module.moving_objects([trail("a", 0, 0), trail("b", 2.13, 16), trail("c", 8.6, 64),
                                       trail("other", 40, 16)])
        self.assertEqual(found, {"a", "b", "c"})

    def test_meteors_on_one_great_circle_do_not_count(self):
        first = trail("a", 0, 0)
        for other in (trail("b", .5, 16), trail("b", 12, 16), trail("b", 2.13, 16, length=6.),
                      trail("b", 2.13, 16, tilt=.8), trail("b", 2.13, 0), trail("b", 2.13 * 20, 320),
                      dict(trail("b", 2.13, 16), time=None)):
            self.assertEqual(module.moving_objects([first, other]), set(), other)

    def test_padded_short_streaks_count_once_three_move_alike(self):
        # 0.52 deg as outlined, but 0.40 deg further on 16 s later: the outline pads the streak
        track = [trail(str(n), .4 * n, 16 * n, length=.52) for n in range(3)]
        self.assertEqual(module.moving_objects(track), {"0", "1", "2"})
        self.assertEqual(module.moving_objects(track[:2]), set())
        uneven = [track[0], track[1], trail("2", .72, 32, length=.52)]
        self.assertEqual(module.moving_objects(uneven), set())


if __name__ == "__main__":
    unittest.main()
