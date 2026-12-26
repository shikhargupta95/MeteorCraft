"""Candidates to radiant trails and auto-selection, on synthetic rectilinear cameras."""
import unittest
from datetime import date, datetime
from tempfile import TemporaryDirectory
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from meteor_align import meteor_radiant as module
from meteor_align.stitch_meteor import forward

SIZE = [6000, 4000]
FOCAL = 3000.


def ray(ra, dec):
    ra, dec = np.deg2rad(ra), np.deg2rad(dec)
    return np.array([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)])


def pointing(ra, dec):
    """Camera-to-ICRS rows: camera_rays @ result."""
    ahead = ray(ra, dec)
    right = np.cross(ahead, [0, 0, 1.])
    right /= np.linalg.norm(right)
    return np.array([right, np.cross(ahead, right), ahead])


ORIENTATION = pointing(150, 25)
RADIANT = ray(152, 22)
CHART = dict(kind=0, center=[2999.5, 1999.5], scale=FOCAL, size=SIZE, pose=ORIENTATION.tolist(), image_signature=["base.tif", 1, 1])


def pixels(rays, orientation=ORIENTATION, focal=FOCAL):
    camera = np.asarray(rays) @ orientation.T
    return camera[:, :2] / camera[:, 2:] * focal + (np.array(SIZE) - 1) / 2


def outline(start, end, **kwargs):
    a, b = pixels([start, end], **kwargs)
    along = (b - a) / np.linalg.norm(b - a)
    across = np.array([-along[1], along[0]]) * 4
    return [(a - across).tolist(), (b - across).tolist(), (b + across).tolist(), (a + across).tolist()]


def shower(rng, offset, length, source=RADIANT):
    axis = np.cross(source, rng.normal(size=3))
    axis /= np.linalg.norm(axis)
    return [Rotation.from_rotvec(axis * np.deg2rad(angle)).apply(source) for angle in (offset, offset + length)]


def model(candidates=(), orientation=ORIENTATION, chart=CHART, error=2.):
    camera = dict(size=SIZE, kind="rectilinear", focal=FOCAL, params=[0.] * 8, orientation=orientation.tolist())
    result = dict(camera=camera, chart=chart, candidates=list(candidates))
    source = np.array([[1500., 1000], [4500, 3000], [3000, 2000], [1000, 3000], [5000, 1000]])
    predicted = forward(source, result)
    result["holdout"] = [dict(source=s.tolist(), target=(p + [error, 0]).tolist(), predicted=p.tolist())
                         for s, p in zip(source, predicted)]
    return result


def candidate(number, ends, **extra):
    polygon = outline(*ends)
    return dict(id=f"candidate-{number}", source=polygon,
                target=forward(np.array(polygon), model()).tolist(), **extra)


def sources(count=12, sporadic=3, seed=4):
    rng = np.random.default_rng(seed)
    result = []
    for index in range(count + sporadic):
        if index < count:
            ends = shower(rng, rng.uniform(8, 20), rng.uniform(4, 8))
        else:
            start = ray(rng.uniform(135, 170), rng.uniform(10, 40))
            end = Rotation.from_rotvec(np.cross(start, rng.normal(size=3)) / 2 * np.deg2rad(12)).apply(start)
            ends = [start, end]
        result.append(dict(id=f"f{index:02}", path=f"f{index:02}.tif", stitch_alignment=model([candidate(1, ends)])))
    return result


def two_showers():
    """14 meteors of the main radiant and 7 of a second one at ray(120, 45)."""
    rng = np.random.default_rng(9)
    rows = sources(14, 0)
    for index in range(7):
        ends = shower(rng, rng.uniform(8, 20), rng.uniform(4, 8), ray(120, 45))
        rows.append(dict(id=f"g{index}", path=f"g{index}.tif", stitch_alignment=model([candidate(1, ends)])))
    return rows


def select(rows, chart=CHART, **kwargs):
    with patch.object(module, "frame_numbers", lambda found: {s["id"]: (3 * i, 15.) for i, s in enumerate(found)}):
        return module.select(rows, rows, chart, randomised=40, **kwargs)


def items(rows):
    return [row["stitch_alignment"]["candidates"][0] for row in rows]


class TrailTests(unittest.TestCase):
    def test_endpoints_follow_the_long_axis_whatever_the_vertex_order(self):
        polygon = [[0, 0], [50, -2], [100, 0], [100, 4], [50, 2], [0, 4]]
        for rows in (polygon, polygon[2:] + polygon[:2], polygon[::-1]):
            np.testing.assert_allclose(sorted(module.endpoints(rows).tolist()), [[0, 2], [100, 2]], atol=1e-9)

    def test_sigma_is_the_holdout_angle_over_the_trail_length(self):
        ends = [ray(150, 25), ray(150, 30)]
        polygon = outline(*ends)
        found = module.trail(polygon, model(error=30), np.eye(3))
        length = np.arccos(ends[0] @ ends[1])
        self.assertAlmostEqual(found["sigma"], 30 / FOCAL / length, delta=.1 * 30 / FOCAL / length)
        # the same pixel error on a base with half the resolution is twice the angle
        coarse = dict(CHART, scale=FOCAL / 2)
        self.assertGreater(module.trail(polygon, model(chart=coarse, error=30), np.eye(3))["sigma"],
                           1.7 * found["sigma"])
        np.testing.assert_allclose(sorted([found["start"][2], found["end"][2]]), [ends[0][2], ends[1][2]], atol=1e-4)

    def test_a_perfect_holdout_still_keeps_the_detection_error(self):
        found = module.trail(outline(ray(150, 25), ray(150, 30)), model(error=0), np.eye(3))
        self.assertGreater(found["sigma"], 0)

    def test_a_trail_outside_the_lens_model_is_left_out(self):
        bent = model()
        bent["camera"]["params"] = [0, 0, 0, 0, 0, 0, -.9, 0]
        self.assertIsNone(module.trail([[0, 0], [5999, 3999], [5999, 3990]], bent, np.eye(3)))


class RotationTests(unittest.TestCase):
    def test_a_panorama_chart_recovers_icrs_from_the_named_stars(self):
        rng = np.random.default_rng(1)
        stars = np.array([ray(rng.uniform(130, 170), rng.uniform(5, 45)) for _ in range(8)])
        fake = SimpleNamespace(star_catalog_IDs=np.arange(100, 108),
                               star_table=np.column_stack([np.zeros((8, 2)), stars]))
        chart_to_icrs = Rotation.from_rotvec([.3, -1.1, .4]).as_matrix()
        flat = {k: v for k, v in CHART.items() if k != "image_signature"}  # a framed panorama keeps a pose
        flat["pose"] = np.eye(3).tolist()
        solved = model(chart=flat, orientation=ORIENTATION @ chart_to_icrs.T)
        solved["holdout"] = [dict(source=p.tolist(), hip=100 + i) for i, p in enumerate(pixels(stars))]
        with patch.object(module, "engine", lambda: fake):
            np.testing.assert_allclose(module.icrs_rotation([solved]), chart_to_icrs, atol=1e-6)
            solved["holdout"] = [dict(source=[0, 0])]
            self.assertIsNone(module.icrs_rotation([solved]))

    def test_external_charts_are_already_icrs(self):
        np.testing.assert_array_equal(module.icrs_rotation([model()]), np.eye(3))


class FrameTests(unittest.TestCase):
    def numbers(self, times, exposure=15.):
        found = [dict(id=f"s{i}", path=f"{9 - i}.tif") for i in range(len(times))]
        stamps = {row["path"]: time for row, time in zip(found, times)}
        with patch.object(module, "frame_metadata", lambda path: {"time_seconds": stamps[path]}), \
                patch.object(module, "_exposure", lambda path: exposure):
            return {key: value[0] for key, value in module.frame_numbers(found).items()}

    def test_only_back_to_back_exposures_are_adjacent(self):
        self.assertEqual(self.numbers([100, 16, 116]), {"s1": 0, "s0": 2, "s2": 3})
        self.assertEqual(self.numbers([0, 100, 200], exposure=None), {"s0": 0, "s1": 1, "s2": 2})

    def test_without_every_capture_time_file_order_stands_in(self):
        self.assertEqual(self.numbers([0, None, 30]), {"s2": 0, "s1": 1, "s0": 2})

    def test_exposure_and_unreadable_files(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "a.jpg"
            exif = Image.Exif()
            exif.get_ifd(34665)[33434] = 13.0
            Image.new("RGB", (4, 4)).save(path, exif=exif)
            self.assertEqual(module._exposure(path), 13.0)
            self.assertIsNone(module._exposure(Path(folder) / "missing.tif"))
            found = [dict(id="m", path=str(Path(folder) / "missing.tif"))]
            self.assertEqual(module.frame_numbers(found), {"m": (0, None)})


class SelectionTests(unittest.TestCase):
    def test_members_are_selected_and_sporadics_are_not(self):
        rows = sources()
        record = select(rows)
        self.assertTrue(record["found"], record.get("reason"))
        self.assertAlmostEqual(record["ra_deg"] % 180, 152, delta=.5)
        self.assertAlmostEqual(abs(record["dec_deg"]), 22, delta=.5)
        self.assertEqual([item["decision"] for item in items(rows)[:12]], ["accepted"] * 12)
        self.assertEqual(sum(item["decision"] == "rejected" for item in items(rows)[12:]), 3)
        self.assertTrue(all(item["auto"] and item["radiant_distance_deg"] >= 0 for item in items(rows)))
        self.assertEqual([item.get("radiant_id") for item in items(rows)[:12]], [1] * 12)
        self.assertEqual((record["candidates"], record["trails"]), (15, 15))

    def test_user_decisions_survive_and_auto_ones_reset_without_a_radiant(self):
        rows = sources()
        items(rows)[0].update(decision="rejected", manual=True)
        items(rows)[12].update(decision="accepted")  # decided before this feature: no auto mark
        select(rows)
        self.assertEqual(items(rows)[0]["decision"], "rejected")
        self.assertEqual(items(rows)[12]["decision"], "accepted")
        record = select(rows[:3] + rows[12:13])
        self.assertFalse(record["found"])
        self.assertIn("4", record["reason"])
        self.assertEqual([item["decision"] for item in items(rows[1:3])], ["pending"] * 2)
        self.assertNotIn("auto", items(rows)[1])
        self.assertNotIn("radiant_id", items(rows)[1])
        self.assertEqual((items(rows)[0]["decision"], items(rows)[12]["decision"]), ("rejected", "accepted"))

    def test_a_hand_drawn_selection_stays_the_users(self):
        rows = sources()
        items(rows)[12].update(id="manual:0", decision="pending")
        select(rows)
        self.assertEqual(items(rows)[12]["decision"], "pending")
        self.assertNotIn("auto", items(rows)[12])

    def test_visibility_comes_from_the_projection_not_the_stored_target(self):
        rows = sources()
        # locate_candidates stores no target for a trail running partly off a photo base; it is still drawn.
        items(rows)[0]["target"] = []
        small = dict(CHART, size=[60, 40])
        self.assertFalse(module._visible(items(rows)[1], rows[1]["stitch_alignment"], small))
        select(rows)
        self.assertEqual((items(rows)[0]["radiant_id"], items(rows)[0]["decision"]), (1, "accepted"))

    def test_a_member_outside_the_base_votes_but_is_not_selected(self):
        rows = sources()
        with patch.object(module, "_visible", side_effect=lambda item, *_: item is not items(rows)[0]):
            select(rows)
        self.assertEqual((items(rows)[0]["radiant_id"], items(rows)[0]["decision"]), (1, "rejected"))

    def test_no_orientation_and_no_candidates_say_why(self):
        rows = sources(5, 0)
        with patch.object(module, "icrs_rotation", lambda models: None):
            record = select(rows)
        self.assertFalse(record["found"])
        self.assertIn("天球朝向", record["reason"])
        self.assertNotIn("decision", items(rows)[0])
        self.assertFalse(select([])["found"])

    def test_every_solver_refusal_has_a_reason(self):
        for result in (dict(code="few", count=2), dict(code="crossing"), dict(code="members", count=3),
                       dict(code="parallel", angle=4.), dict(code="empty"),
                       dict(code="chance", significance=dict(observed=6, p99=8))):
            self.assertTrue(module._reason(result))

    def test_every_radiant_is_listed_and_only_the_main_one_is_selected(self):
        rows = two_showers()
        record = select(rows)
        main, second = record["radiants"]
        self.assertEqual((main["ra_deg"], main["dec_deg"], main["ticked"]), (record["ra_deg"], record["dec_deg"], True))
        self.assertFalse(second["ticked"])
        members = [item for item in items(rows) if item.get("radiant_id") == 2]
        self.assertEqual(len(members), second["inliers"])
        self.assertGreaterEqual(len(members), 5)
        self.assertEqual({item["decision"] for item in members}, {"rejected"})
        self.assertLess(max(item["radiant_distance_deg"] for item in members), 5)  # to their own radiant
        self.assertNotIn("ticks", record)  # defaults are not remembered

    def test_ticks_select_by_position_and_keep_the_users_own_choices(self):
        rows = two_showers()
        record = select(rows)
        main, second = [(row["ra_deg"], row["dec_deg"]) for row in record["radiants"]]
        items(rows)[0].update(decision="accepted", manual=True)
        ticks = module.set_tick(module.set_tick(None, second, True), main, False)
        record = select(rows, ticks=ticks)
        self.assertEqual([row["ticked"] for row in record["radiants"]], [False, True])
        for row, item in zip(rows[1:], items(rows)[1:]):  # a member off the base is never selected
            wanted = item.get("radiant_id") == 2 and module._visible(item, row["stitch_alignment"], CHART)
            self.assertEqual(item["decision"], "accepted" if wanted else "rejected", row["id"])
        self.assertIn("accepted", [item["decision"] for item in items(rows)[1:]])
        self.assertEqual(items(rows)[0]["decision"], "accepted")
        self.assertEqual(record["ticks"], ticks)
        self.assertEqual(module.set_tick(ticks, second, None), [t for t in ticks if not t[2]])

    def test_a_tick_leaves_a_neighbouring_radiant_alone(self):
        record = dict(radiants=[dict(ra_deg=100., dec_deg=0.), dict(ra_deg=104., dec_deg=0.)],
                      ticks=module.set_tick(None, (104, 0), True))
        record["ticks"] = module.set_tick(record["ticks"], (100, 0), False)
        module.apply_ticks(record)
        self.assertEqual([row["ticked"] for row in record["radiants"]], [False, True])

    def test_a_radiant_is_named_from_the_capture_date(self):
        with patch.object(module, "_night", lambda found: date(2026, 11, 17)):  # the synthetic radiant: Leonids
            self.assertEqual(select(sources())["radiants"][0]["shower"], "LEO")
        with patch.object(module, "_night", lambda found: date(2026, 5, 1)):
            self.assertNotIn("shower", select(sources())["radiants"][0])
        self.assertNotIn("shower", select(sources())["radiants"][0])  # unreadable frames: no date, no name

    def test_the_night_is_the_first_known_capture_time(self):
        stamps = {"b": None, "c": datetime(2026, 12, 14, 23).timestamp()}
        def metadata(path):
            if path not in stamps:
                raise OSError(path)
            return {"time_seconds": stamps[path]}
        with patch.object(module, "frame_metadata", metadata):
            self.assertEqual(module._night([{"path": p} for p in "abc"]), date(2026, 12, 14))


class UserRadiantTests(unittest.TestCase):
    def test_the_automatic_position_typed_in_selects_the_same(self):
        rows = sources()
        automatic = select(rows)
        expected = [(item["decision"], item.get("radiant_id")) for item in items(rows)]
        record = select(rows, user=[automatic["ra_deg"], automatic["dec_deg"]])
        self.assertEqual([(item["decision"], item.get("radiant_id")) for item in items(rows)], expected)
        self.assertEqual((record["found"], record["inliers"], record["user"]),
                         (True, automatic["inliers"], [automatic["ra_deg"], automatic["dec_deg"]]))
        self.assertNotIn("sigma_deg", record)

    def test_the_second_radiant_is_the_same_as_the_automatic_runs(self):
        rows = two_showers()
        automatic = select(rows)
        record = select(rows, user=[automatic["ra_deg"], automatic["dec_deg"]])
        self.assertEqual(record["radiants"][1], automatic["radiants"][1])

    def test_a_moved_radiant_reselects_but_never_the_users_own_choices(self):
        rows = sources()
        items(rows)[0].update(decision="accepted", manual=True)
        record = select(rows, user=[20., -60.])
        self.assertLess(record["inliers"], 5)  # no minimum or significance test for a radiant the user set
        self.assertTrue(record["found"])
        self.assertEqual((record["ra_deg"], record["dec_deg"]), (20., -60.))
        self.assertEqual(items(rows)[0]["decision"], "accepted")
        self.assertLess(sum(item["decision"] == "accepted" for item in items(rows)[1:]), 4)

    def test_only_a_weak_typed_radiant_is_warned_about_and_it_still_applies(self):
        rows = sources()
        automatic = select(rows)
        with self.assertNoLogs(module.__name__, "WARNING"):
            select(rows, user=[automatic["ra_deg"], automatic["dec_deg"]])
        with self.assertLogs(module.__name__, "WARNING") as logs:
            record = select(rows, user=[20., -60.])
        self.assertIn(f"only {record['inliers']} member trails", logs.output[0])
        self.assertEqual((record["found"], record["user"]), (True, [20., -60.]))

    def test_a_setting_survives_having_nothing_to_select(self):
        record = select([], user=[1., 2.])
        self.assertEqual((record["found"], record["user"]), (False, [1., 2.]))

    def test_the_picked_antipode_is_matched_by_position(self):
        rows = sources()
        automatic = select(rows)
        self.assertNotIn("picked", automatic)
        other = automatic["antipode"]
        for pick in (other, [(other[0] + 2) % 360, other[1]]):  # the next run's radiant moves a little
            record = select(rows, prefer=pick)
            np.testing.assert_allclose([record["ra_deg"], record["dec_deg"]], other, atol=1e-6)
            np.testing.assert_allclose(record["antipode"], [automatic["ra_deg"], automatic["dec_deg"]], atol=1e-6)
            self.assertEqual((record["picked"], record["prefer"]), (True, pick))
        back = select(rows, prefer=record["antipode"])
        np.testing.assert_allclose([back["ra_deg"], back["dec_deg"]], [automatic["ra_deg"], automatic["dec_deg"]],
                                   atol=1e-6)
        self.assertEqual([item["decision"] for item in items(rows)[:12]], ["accepted"] * 12)

    def test_a_merged_track_is_in_or_out_together(self):
        rows = sources(12, 0)
        start = shower(np.random.default_rng(2), 30, 4)
        step = Rotation.from_rotvec(np.cross(start[0], start[1]) / np.linalg.norm(np.cross(*start))
                                    * np.deg2rad(4.5))
        for index, ends in enumerate((start, step.apply(start).tolist())):
            rows.append(dict(id=f"t{index}", path=f"t{index}.tif",
                             stitch_alignment=model([candidate(1, np.asarray(ends))])))
        with patch.object(module, "frame_numbers",
                          lambda found: {s["id"]: (i if s["id"][0] == "t" else 10 * i, 15.)
                                         for i, s in enumerate(found)}):
            record = module.select(rows, rows, CHART, user=[152., 22.])
        self.assertEqual((record["merged"], record["inliers"]), (1, 14))
        self.assertEqual([item["radiant_id"] for item in items(rows)[-2:]], [1, 1])


class NotMeteorTests(unittest.TestCase):
    def test_ticking_a_radiant_never_accepts_a_non_meteor(self):
        # A non-meteor can carry a stale radiant_id; only the user's own tick may blend it.
        record = dict(radiants=[dict(ticked=True)])
        smear = dict(id="c1", radiant_id=1, not_meteor="star_smear", decision="rejected", auto=True)
        ticked = dict(id="c2", radiant_id=1, not_meteor="satellite", decision="accepted")  # the user's tick
        with patch.object(module, "_visible", return_value=True):
            module.decide([(None, smear), (None, ticked)], record, None)
        self.assertEqual((smear["decision"], ticked["decision"]), ("rejected", "accepted"))

    def test_a_smear_and_a_blinking_light_are_rejected_and_do_not_vote(self):
        rows = sources()
        items(rows)[0]["smear"] = True
        items(rows)[1]["blinks"] = True
        record = select(rows)
        self.assertEqual([(item.get("not_meteor"), item["decision"], item.get("radiant_id"))
                          for item in items(rows)[:2]],
                         [("star_smear", "rejected", None), ("aircraft", "rejected", None)])
        self.assertEqual((record["candidates"], record["trails"], record["inliers"]), (13, 13, 10))

    def test_they_stay_rejected_without_a_radiant_and_without_orientation(self):
        rows = sources(3, 0)
        items(rows)[0]["smear"] = True
        self.assertFalse(select(rows)["found"])
        self.assertEqual(items(rows)[0]["decision"], "rejected")
        self.assertNotIn("decision", items(rows)[1])
        with patch.object(module, "icrs_rotation", lambda models: None):
            select(rows)
        self.assertEqual((items(rows)[0]["not_meteor"], items(rows)[0]["decision"]), ("star_smear", "rejected"))

    def test_the_users_tick_wins_and_the_trail_still_does_not_vote(self):
        rows = sources()
        items(rows)[0].update(smear=True, decision="accepted", manual=True)
        record = select(rows)
        self.assertEqual((items(rows)[0]["decision"], items(rows)[0]["not_meteor"], record["inliers"]),
                         ("accepted", "star_smear", 11))

    def test_a_hand_drawn_selection_is_never_judged(self):
        rows = sources()
        items(rows)[0].update(id="manual:0", smear=True)
        select(rows)
        self.assertNotIn("not_meteor", items(rows)[0])

    def test_a_trail_that_moves_on_between_frames_is_a_satellite(self):
        rows = sources()
        axis = np.cross(ray(140, 30), ray(143, 33))
        axis /= np.linalg.norm(axis)
        times = {}
        for index in range(2):  # 2 degrees in 15 s, seen again 16 s later
            ends = [Rotation.from_rotvec(axis * np.deg2rad(angle)).apply(ray(140, 30))
                    for angle in (index * 32 / 15, index * 32 / 15 + 2)]
            rows.append(dict(id=f"s{index}", path=f"s{index}.tif", stitch_alignment=model([candidate(1, ends)])))
            times[f"s{index}.tif"] = 16. * index
        with patch.object(module, "frame_metadata", lambda path: {"time_seconds": times.get(path)}):
            select(rows)
        self.assertEqual([item.get("not_meteor") for item in items(rows)[-2:]], ["satellite"] * 2)
        self.assertEqual(sum("not_meteor" in item for item in items(rows)), 2)
        select(rows[:-1])  # alone it is one trail like any other
        self.assertNotIn("not_meteor", items(rows)[-2])


class AntipodeTests(unittest.TestCase):
    def resolve(self, direction, mask, measured=False):
        result = dict(radiant=direction.tolist(), direction_measured=measured)
        first, other = module.resolve_antipode(result, CHART, np.eye(3), mask)
        return first, other

    def test_the_base_horizon_picks_the_direction(self):
        sky = np.full((SIZE[1], SIZE[0]), 255, np.uint8)
        ground = np.zeros_like(sky)
        inside = ORIENTATION[2]
        for direction, mask, expected in ((inside, sky, inside), (-inside, sky, inside),
                                          (inside, ground, -inside), (-inside, ground, -inside)):
            first, other = module.resolve_antipode(
                dict(radiant=direction.tolist(), direction_measured=False), CHART, np.eye(3), mask)
            np.testing.assert_allclose(first, expected)
            self.assertIsNone(other)

    def test_outside_the_base_or_without_a_mask_both_are_offered(self):
        sideways = np.array([1., 0, 0]) @ ORIENTATION  # 90 degrees off the photo's axis
        for mask in (None, np.zeros((SIZE[1], SIZE[0]), np.uint8)):
            first, other = self.resolve(sideways, mask)
            np.testing.assert_allclose(first, -other)
        self.assertIsNone(self.resolve(sideways, None, measured=True)[1])


class CarryTests(unittest.TestCase):
    def test_only_the_users_decisions_return_to_the_same_outline(self):
        edited = outline(ray(150, 25), ray(150, 30))
        old = [dict(source=[1], decision="accepted", manual=True, outline=edited, target=[3]),
               dict(source=[4], decision="accepted", auto=True)]
        fresh_model = model([dict(source=[1], target=[9]), dict(source=[4])])
        module.carry_decisions(dict(candidates=old), ["a", "same"], fresh_model, ["b", "same"])
        first, second = fresh_model["candidates"]
        self.assertEqual((first["decision"], first["manual"], first["outline"]), ("accepted", True, edited))
        np.testing.assert_allclose(first["target"], forward(np.array(edited), fresh_model))  # not the old one
        self.assertEqual(second, dict(source=[4]))
        for previous, binding in ((None, None), (dict(candidates=old), ["a", "other"])):
            fresh = [dict(source=[1])]
            module.carry_decisions(previous, binding, dict(candidates=fresh), ["b", "same"])
            self.assertEqual(fresh, [dict(source=[1])])


if __name__ == "__main__":
    unittest.main()
