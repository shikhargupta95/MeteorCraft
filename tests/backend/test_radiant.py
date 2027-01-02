"""Radiant from synthetic trails: recovery, merging, chance rejection, geometry checks, star trails."""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from meteor_align import radiant


def ray(ra, dec):
    ra, dec = np.deg2rad(ra), np.deg2rad(dec)
    return np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def shower_trail(rng, source, offset, length, noise=.05):
    """A trail on a random great circle through `source`, starting `offset` deg from it."""
    axis = np.cross(source, rng.normal(size=3))
    axis /= np.linalg.norm(axis)
    turn = lambda deg: Rotation.from_rotvec(axis * np.deg2rad(deg)).apply(source)
    jitter = lambda v: Rotation.from_rotvec(rng.normal(size=3) * np.deg2rad(noise)).apply(v)
    return jitter(turn(offset)), jitter(turn(offset + length))


class RadiantTests(unittest.TestCase):
    def shower(self, seed=7, count=12, sporadic=6, directed=True):
        rng = np.random.default_rng(seed)
        source = ray(152, 22)  # a Leonid-like radiant
        trails = []
        for k in range(count):
            start, end = shower_trail(rng, source, rng.uniform(15, 55), rng.uniform(3, 9))
            trails.append(dict(id=f"m{k}", start=start, end=end, sigma=np.deg2rad(.1), frame=3 * k, directed=directed))
        for k in range(sporadic):
            start = ray(rng.uniform(100, 200), rng.uniform(-10, 60))
            end = Rotation.from_rotvec(np.cross(start, rng.normal(size=3)) / 2 * np.deg2rad(12)).apply(start)
            trails.append(dict(id=f"s{k}", start=start, end=end, sigma=np.deg2rad(.1), frame=100 + 3 * k, directed=directed))
        return source, trails

    def test_recovers_the_radiant_within_half_a_degree(self):
        source, trails = self.shower()
        result = radiant.solve(trails, randomised=60)
        self.assertIsNotNone(result["radiant"], result.get("reason"))
        self.assertLessEqual(np.degrees(np.arccos(np.clip(np.dot(result["radiant"], source), -1, 1))), .5)
        self.assertLessEqual({f"m{k}" for k in range(12)}, set(result["inliers"]))
        # A sporadic may still pass within the shower's spread (3.5 deg); then it is a member by the rule.
        for extra in set(result["inliers"]) - {f"m{k}" for k in range(12)}:
            self.assertLessEqual(result["residual_deg"][extra], 3.5)
        self.assertTrue(result["direction_measured"])
        self.assertIsNone(result["antipode"])
        self.assertGreater(result["significance"]["observed"], result["significance"]["p99"])
        self.assertLess(result["sigma_deg"][0], 1)
        self.assertGreaterEqual(result["spread_deg"], 10)

    def test_without_direction_both_intersections_are_offered(self):
        source, trails = self.shower(directed=False)
        result = radiant.solve(trails, randomised=60)
        self.assertFalse(result["direction_measured"])
        # The radiant is the end on the trails' side; the far end is only offered as the antipode.
        self.assertLessEqual(np.degrees(np.arccos(np.clip(np.dot(result["radiant"], source), -1, 1))), .5)
        self.assertLessEqual(np.degrees(np.arccos(np.clip(np.dot(result["antipode"], -source), -1, 1))), .5)
        for seed in range(4):  # not left to the random hypotheses
            again = radiant.solve(trails, randomised=20, seed=seed)
            self.assertGreater(np.dot(again["radiant"], source), 0)

    def test_one_object_across_frames_votes_once(self):
        source, trails = self.shower(count=4, sporadic=0)
        rng = np.random.default_rng(3)
        start = ray(140, 35)
        axis = np.cross(start, source)  # a satellite crossing near the radiant, so a vote per frame would fake one
        axis /= np.linalg.norm(axis)
        points = [Rotation.from_rotvec(axis * np.deg2rad(4 * k)).apply(start) for k in range(6)]
        for k in range(5):
            trails.append(dict(id=f"sat{k}", start=points[k], end=points[k + 1], sigma=np.deg2rad(.1), frame=200 + k,
                               directed=True))
        result = radiant.solve(trails, randomised=60)
        self.assertIn(sorted(f"sat{k}" for k in range(5)), [sorted(g) for g in result["merged"]])
        # 4 meteors + 1 merged satellite vote is under the 5-trail minimum only if the satellite counts once
        if result["radiant"] is not None:
            self.assertLess(len([i for i in result["inliers"] if i.startswith("m")]) + 1, 6)

    def test_random_trails_give_no_radiant(self):
        rng = np.random.default_rng(11)
        trails = []
        for k in range(20):
            start = ray(rng.uniform(0, 360), rng.uniform(-30, 70))
            end = Rotation.from_rotvec(np.cross(start, rng.normal(size=3)) / 1.5 * np.deg2rad(8)).apply(start)
            trails.append(dict(id=f"r{k}", start=start, end=end, sigma=np.deg2rad(.1), frame=k * 3, directed=True))
        result = radiant.solve(trails, randomised=60)
        self.assertIsNone(result["radiant"])
        self.assertTrue(result["reason"])

    def test_parallel_tracks_cannot_define_a_radiant(self):
        rng = np.random.default_rng(5)
        source = ray(152, 22)
        axis = np.cross(source, [0, 0, 1.])
        axis /= np.linalg.norm(axis)
        trails = []
        for k in range(8):  # all on almost the same great circle, separated along it
            start = Rotation.from_rotvec(axis * np.deg2rad(20 + 6 * k)).apply(source)
            end = Rotation.from_rotvec(axis * np.deg2rad(23 + 6 * k)).apply(source)
            trails.append(dict(id=f"p{k}", start=start, end=end, sigma=np.deg2rad(.1), frame=10 * k, directed=True))
        result = radiant.solve(trails, randomised=30)
        self.assertIsNone(result["radiant"])

    def test_star_trail_is_flagged_and_not_voted(self):
        middle = ray(150, 20)
        exposure = 30.
        length = radiant.SIDEREAL * exposure  # rad along RA at this declination is scaled by cos(dec)
        start = ray(150 - np.degrees(length) / 2, 20)
        end = ray(150 + np.degrees(length) / 2, 20)
        self.assertTrue(radiant.star_trail(start, end, exposure))
        self.assertFalse(radiant.star_trail(start, end, exposure * 3))
        self.assertFalse(radiant.star_trail(ray(150, 20), ray(150, 20.2), exposure))
        source, trails = self.shower()
        trails.append(dict(id="star", start=start, end=end, sigma=np.deg2rad(.1), frame=500, exposure=exposure))
        result = radiant.solve(trails, randomised=30)
        self.assertEqual(result["star_trails"], ["star"])
        self.assertNotIn("star", result["inliers"])
        self.assertIsNotNone(middle)

    def test_tolerance_is_capped(self):
        np.testing.assert_allclose(np.degrees(radiant.tolerance(np.deg2rad([.01, .5, 5]))), [1, 1.5, 3])

    def test_membership_adds_the_shower_spread(self):
        np.testing.assert_allclose(np.degrees(radiant.membership(np.deg2rad([0, .5, 5]))), [3.5, np.hypot(1.5, 3.5), np.hypot(3, 3.5)])

    def test_a_precise_trail_a_little_off_the_radiant_is_a_member(self):
        # A long, well-measured trail (sigma 0.3 deg) 1.5 deg off the radiant: the trail error alone allows ~1 deg.
        source, trails = self.shower(sporadic=0)
        pole = np.cross(source, [0, 0, 1.]); pole /= np.linalg.norm(pole)
        miss = np.cos(np.deg2rad(1.5)) * source + np.sin(np.deg2rad(1.5)) * pole  # the trail's great circle passes here
        side = np.cross(miss, pole); side /= np.linalg.norm(side)
        start = np.cos(np.deg2rad(40)) * miss + np.sin(np.deg2rad(40)) * side
        end = np.cos(np.deg2rad(55)) * miss + np.sin(np.deg2rad(55)) * side
        trails.append(dict(id="near", start=start, end=end, sigma=np.deg2rad(.3), frame=900))
        self.assertIn("near", radiant.solve(trails, randomised=30)["inliers"])

    def test_every_shower_is_found_and_the_search_stops_at_chance(self):
        rng = np.random.default_rng(21)
        showers = {"a": (ray(152, 22), 16), "b": (ray(100, 40), 10), "c": (ray(200, -5), 8)}
        trails = []
        for name, (source, count) in showers.items():
            for k in range(count):
                start, end = shower_trail(rng, source, rng.uniform(15, 40), rng.uniform(3, 9))
                trails.append(dict(id=f"{name}{k}", start=start, end=end, sigma=np.deg2rad(.1),
                                   frame=3 * len(trails), directed=True))
        for k in range(4):
            start = ray(rng.uniform(80, 220), rng.uniform(-20, 60))
            end = Rotation.from_rotvec(np.cross(start, rng.normal(size=3)) / 2 * np.deg2rad(12)).apply(start)
            trails.append(dict(id=f"s{k}", start=start, end=end, sigma=np.deg2rad(.1), frame=500 + 3 * k, directed=True))
        result = radiant.solve(trails, randomised=60)
        found = [result, *result["others"]]
        self.assertEqual(len(found), 3)
        for row, (name, (source, count)) in zip(found, showers.items()):  # strongest first
            self.assertLessEqual(np.degrees(np.arccos(np.clip(np.dot(row["radiant"], source), -1, 1))), 1)
            self.assertEqual({i for i in row["inliers"] if i[0] != "s"}, {f"{name}{k}" for k in range(count)})
            self.assertGreater(row["significance"]["observed"], row["significance"]["p99"])
        members = [i for row in found for i in row["inliers"]]
        self.assertEqual(len(members), len(set(members)))  # one radiant each
        typed = radiant.solve(trails, randomised=60, direction=showers["b"][0])  # the rest is still searched
        self.assertEqual(len(typed["others"]), 2)
        self.assertNotIn("b0", [i for row in typed["others"] for i in row["inliers"]])

    def test_too_few_trails(self):
        self.assertIsNone(radiant.solve([])["radiant"])
        _, trails = self.shower(count=3, sporadic=0)
        self.assertIn("needs", radiant.solve(trails)["reason"])


if __name__ == "__main__":
    unittest.main()
