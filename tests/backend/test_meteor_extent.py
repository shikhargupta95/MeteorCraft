"""Tips and glow beyond the reviewed outline, on synthetic trails."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile

from meteor_align import meteor_extent
from meteor_align.stitch_meteor_layer import _sky_signal

SKY, NOISE = 8000., 300.
# The reviewed band: the bright part of a trail along y = 300, from x = 300 to 600.
BAND = [[300, 291], [600, 291], [600, 309], [300, 309]]


def trail(end=600, taper=0, glow=0., brightness=12000., star=None):
    y, x = np.mgrid[0:600, 0:1000].astype(np.float32)
    along = np.where((x >= 300) & (x <= end), 1., 0.)
    if taper:
        along = np.where((x > end) & (x <= end + taper), 1 - (x - end) / taper * .8, along)
    d = y - 300
    image = SKY + along * (brightness * np.exp(-d * d / 8) + glow * np.exp(-d * d / (2 * 30. ** 2)))
    if star:
        image += 40000 * np.exp(-((x - star[0]) ** 2 + (y - star[1]) ** 2) / 12)
    image += np.random.default_rng(1).normal(0, NOISE, image.shape)
    return np.repeat(np.clip(image, 0, 65535).astype(np.uint16)[..., None], 3, axis=2)


class MeteorExtentTests(unittest.TestCase):
    def outline(self, pixels, **candidate):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "frame.tif"
        tifffile.imwrite(path, pixels, photometric="rgb")
        return meteor_extent.blend_outline(str(path), {"id": "candidate-1", "source": BAND, **candidate})

    def test_a_thinning_tip_is_included(self):
        polygon = np.asarray(self.outline(trail(taper=120)))
        self.assertGreater(polygon[:, 0].max(), 690)
        self.assertLess(polygon[:, 0].max(), 735)
        self.assertAlmostEqual(polygon[:, 0].min(), 300, delta=8)

    def test_a_trail_found_only_in_part_is_followed_to_its_end(self):
        part = [[300, 291], [400, 291], [400, 309], [300, 309]]
        polygon = np.asarray(self.outline(trail(end=900, brightness=40000), source=part))
        self.assertGreater(polygon[:, 0].max(), 890)

    def test_a_star_beside_the_end_does_not_stretch_it(self):
        polygon = np.asarray(self.outline(trail(star=(625, 301))))
        self.assertLess(polygon[:, 0].max(), 615)

    def test_glow_widens_a_bright_trail_only(self):
        bright = self.outline(trail(glow=9000, brightness=40000))
        self.assertGreater(np.ptp(np.asarray(bright)[:, 1]), 140)
        self.assertGreater(max(bright.trail["widths"]), 50)
        faint = self.outline(trail(brightness=1500))
        self.assertFalse(any(getattr(faint, "trail", None) and faint.trail["widths"] or ()))
        self.assertLess(np.ptp(np.asarray(faint)[:, 1]), 24)

    def test_a_wide_excess_beside_an_unsaturated_trail_is_not_a_glow(self):
        outline = self.outline(trail(glow=5000, brightness=12000))  # sky gradient, land edge or haze
        self.assertFalse(any(getattr(outline, "trail", None) and outline.trail["widths"] or ()))

    def test_level_light_beside_a_bright_trail_is_not_a_glow(self):
        pixels = trail(brightness=40000).astype(float)
        y = np.abs(np.arange(pixels.shape[0]) - np.argmax(pixels[:, 300].sum(axis=1)))
        pixels[y <= 120] += 4000  # a level band either side, as sky between two dark trees looks
        outline = self.outline(np.clip(pixels, 0, 65535).astype(np.uint16))
        self.assertLess(np.ptp(np.asarray(outline)[:, 1]), 60)

    def test_glow_fades_to_nothing_before_the_edge_without_stars(self):
        pixels = trail(glow=9000, brightness=40000, star=(450, 340))
        outline = self.outline(pixels)
        signal, mask = _sky_signal(pixels, np.asarray(outline), False, outline.trail)
        light = signal[..., 0]
        rows = np.flatnonzero(mask[:, 450])
        self.assertGreater(light[325, 450], 10 * light[rows[[0, -1]] , 450].max() + .002)
        self.assertLess(light[rows[:4], 450].max(), .001)
        self.assertLess(light[rows[-4:], 450].max(), .001)
        self.assertLess(light[340, 450], 1.5 * light[260, 450] + .002)  # the star is not taken as glow
        end = int(np.asarray(outline)[:, 0].max())
        self.assertLess(light[260:276, end - 6].max(), .2 * light[260:276, 450].max() + .001)  # no flat cap

    def test_a_tip_under_the_noise_floor_still_reaches_the_blend(self):
        pixels = trail(taper=120, brightness=1500)
        outline = self.outline(pixels)
        shape = getattr(outline, "trail", None)
        self.assertIsNotNone(shape)
        polygon = np.asarray(outline)
        lifted = _sky_signal(pixels, polygon, False, shape)[0]
        plain = _sky_signal(pixels, polygon, False)[0]
        tip = np.s_[298:303, 620:660, 0]
        self.assertGreater(lifted[tip].mean(), 1.2 * plain[tip].mean())
        np.testing.assert_array_equal(lifted[330:], plain[330:])

    def test_stars_and_grain_beside_a_trail_are_left_out_of_an_automatic_outline(self):
        y, x = np.mgrid[0:400, 0:600].astype(np.float32)
        axis = np.array([np.cos(.6), np.sin(.6)], np.float32)
        along = (x - 100) * axis[0] + (y - 60) * axis[1]
        across = -(x - 100) * axis[1] + (y - 60) * axis[0]
        image = SKY + 12000 * np.exp(-across ** 2 / 8) * ((along >= 0) & (along <= 400))
        stars = [np.array([100, 60]) + t * axis + d * np.array([-axis[1], axis[0]])
                 for t, d in ((100, 8), (220, -8), (300, 7))]
        for cx, cy in stars:
            image = image + 20000 * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / 6)
        image += np.random.default_rng(2).normal(0, NOISE, image.shape)
        pixels = np.repeat(np.clip(image, 0, 65535).astype(np.uint16)[..., None], 3, axis=2)
        side = 12 * np.array([-axis[1], axis[0]])
        start, end = np.array([100, 60]), np.array([100, 60]) + 400 * axis
        polygon = np.array([start - side, end - side, end + side, start + side])

        before = _sky_signal(pixels, polygon, False)[0][..., 0]
        signal, mask = _sky_signal(pixels, polygon, False, automatic=True)
        after = signal[..., 0]
        for cx, cy in stars:
            spot = np.s_[int(cy) - 1:int(cy) + 2, int(cx) - 1:int(cx) + 2]
            self.assertGreater(before[spot].mean(), .05)
            self.assertLess(after[spot].mean(), .15 * before[spot].mean())
        inside, core = mask > 0, np.abs(across) <= 1.5
        grain = inside & (np.abs(across) > 7)
        for cx, cy in stars:
            grain &= (x - cx) ** 2 + (y - cy) ** 2 > 100
        self.assertLess(after[grain].sum(), .5 * before[grain].sum())
        for part in ((along >= 0) & (along < 15), (along > 60) & (along < 340), (along > 385) & (along <= 400)):
            np.testing.assert_allclose(after[inside & core & part], before[inside & core & part], rtol=.02)

    def test_a_faint_trail_is_not_dimmed_by_leaving_stars_out(self):
        polygon = np.array([[300, 291], [600, 291], [600, 309], [300, 309]], float)
        pixels = trail(brightness=2 * NOISE)
        before = _sky_signal(pixels, polygon, False)[0][298:303, 310:590, 0]
        after = _sky_signal(pixels, polygon, False, automatic=True)[0][298:303, 310:590, 0]
        self.assertGreater(after.sum(), .95 * before.sum())

    def test_one_trail_reported_twice_is_blended_once(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "frame.tif"
        tifffile.imwrite(path, trail(taper=120), photometric="rgb")
        part = [[450, 291], [590, 291], [590, 309], [450, 309]]
        rows = [{"id": "candidate-2", "source": part}, {"id": "candidate-1", "source": BAND}]
        first, second = meteor_extent.blend_outlines(str(path), rows)
        self.assertEqual((first is None) + (second is None), 1)
        rows[0]["id"] = "manual:1"
        self.assertNotIn(None, meteor_extent.blend_outlines(str(path), rows))

    def test_hand_drawn_and_edited_outlines_are_used_as_they_are(self):
        pixels = trail(taper=120, glow=9000, brightness=40000)
        manual = self.outline(pixels, id="manual:1")
        self.assertIs(manual, BAND)
        self.assertNotIsInstance(manual, meteor_extent.Outline)  # nothing is filtered out of it either
        edited = [[1, 1], [9, 1], [9, 9]]
        self.assertIs(self.outline(pixels, outline=edited), edited)


if __name__ == "__main__":
    unittest.main()
