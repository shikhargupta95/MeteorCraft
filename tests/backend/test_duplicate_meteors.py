import unittest

import numpy as np

from meteor_align.duplicate_meteors import _time, same_meteors

WIDTH = 6048


def trail(start=(1000, 1000), angle=30, length=400, offset=0, along=0, thick=6):
    """An outline like a candidate's target: a thin strip, shifted across and along its own line."""
    u = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
    n = np.array([-u[1], u[0]])
    a = np.asarray(start, dtype=float) + n * offset + u * along
    b = a + u * length
    return [(a - n * thick).tolist(), (b - n * thick).tolist(), (b + n * thick).tolist(), (a + n * thick).tolist()]


class SameMeteorTests(unittest.TestCase):
    cameras = {"a.tif": ["Nikon"], "b.tif": ["Sony"], "c.tif": ["Nikon"], "unknown.tif": None}

    def pairs(self, first, second, paths=("a.tif", "b.tif"), times=None, width=WIDTH, **extra):
        items = [("one", paths[0], {"target": first}), ("two", paths[1], {"target": second, **extra})]
        return same_meteors(items, width, self.cameras.get, (times or {}).get)

    def assertPair(self, result):
        self.assertEqual(result, {"one": ["two"], "two": ["one"]})

    def test_a_few_pixels_apart_is_the_same_meteor(self):
        self.assertPair(self.pairs(trail(), trail(offset=8)))

    def test_partial_tilted_and_reversed_outlines_still_match(self):
        other = trail(angle=33, length=150, along=200, offset=-5)
        self.assertPair(self.pairs(trail(), other[::-1]))
        self.assertPair(self.pairs(trail(angle=30), trail(angle=210, along=-400)))

    def test_clocks_two_minutes_apart_or_missing(self):
        self.assertPair(self.pairs(trail(), trail(offset=2), times={"a.tif": 1000., "b.tif": 1130.}))
        self.assertPair(self.pairs(trail(), trail(offset=2), times={"a.tif": 1000.}))

    def test_what_is_not_the_same_meteor(self):
        near = trail(offset=2)
        for label, result in {
            "110 px across": self.pairs(trail(), trail(offset=110)),
            "over width/300": self.pairs(trail(), trail(offset=25)),
            "one camera": self.pairs(trail(), near, paths=("a.tif", "c.tif")),
            "unknown camera": self.pairs(trail(), near, paths=("a.tif", "unknown.tif")),
            "an hour apart": self.pairs(trail(), near, times={"a.tif": 0., "b.tif": 3600.}),
            "no overlap": self.pairs(trail(), trail(along=600)),
            "not parallel": self.pairs(trail(), trail(angle=40)),
            "star trail": self.pairs(trail(), near, star_trail=True),
            "satellite": self.pairs(trail(), near, not_meteor="satellite"),
            "outside the base": self.pairs(trail(), []),
            "no base width": self.pairs(trail(), near, width=0),
        }.items():
            self.assertEqual(result, {}, label)

    def test_decisions_do_not_matter_and_nothing_is_changed(self):
        first, second = {"target": trail(), "decision": "rejected"}, {"target": trail(offset=3)}
        before = repr((first, second))
        self.assertPair(same_meteors([("one", "a.tif", first), ("two", "b.tif", second)], WIDTH,
                                     self.cameras.get, lambda path: None))
        self.assertEqual(repr((first, second)), before)

    def test_a_frame_that_is_no_tiff_has_no_time(self):
        self.assertIsNone(_time(__file__))


if __name__ == "__main__":
    unittest.main()
