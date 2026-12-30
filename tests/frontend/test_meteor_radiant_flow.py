"""Radiant selection through a real project session: solve, store, toggle, undo, reopen, UI lists."""
from functools import partial
import os
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

import numpy as np
import tifffile
from PIL import ImageCms

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt5 import QtCore, QtWidgets
from PyQt5.QtTest import QTest

from meteor_align import external_panorama, meteor_radiant, stitch_meteor, stitch_meteor_layer
from meteor_align.i18n import tr
from meteorcraft_ui.app import ProjectController
from meteorcraft_ui.application import reference_actions, relative_tools as actions
from meteorcraft_ui.application.session import ProjectSession
from meteorcraft_ui.backend.relative_tools import RelativeBackend
from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui import meteor_lists, relative_tools as relative_dialogs
from meteorcraft_ui.ui.window import MainWindow

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from test_meteor_radiant import CHART, SIZE, sources as synthetic, two_showers  # noqa: E402


class Flow(unittest.TestCase):
    """A project whose frames are already aligned to an external base, so solve() only reviews them."""

    def make_rows(self):
        return synthetic(8, 2)

    def setUp(self):
        root = Path(__file__).resolve().parents[2]
        folder = TemporaryDirectory(ignore_cleanup_errors=True)  # a window can still hold the TIFF
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.session = ProjectSession(root)
        self.session.create("radiant", self.folder)
        self.addCleanup(lambda: self.session.close())
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        self.rows = self.make_rows()
        files = []
        for row in self.rows:
            files.append(self.folder / row["path"])
            tifffile.imwrite(files[-1], np.full((32, 48, 3), len(files), np.uint8), photometric="rgb",
                             iccprofile=profile)
        token = actions.capture(self.session)[0]
        self.session.apply_material_import(self.session.scan_materials(files), "meteor", token)
        self.use_base("base.tif")

    def use_base(self, name, level=0):
        """Adopt an external base and give every frame a current alignment to it."""
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        base = self.folder / name
        tifffile.imwrite(base, np.full((SIZE[1], SIZE[0], 3), level, np.uint8), photometric="rgb",
                         compression="zlib", iccprofile=profile)
        record = reference_actions.inspect_image(self.session, base)
        record["external_chart"] = dict(
            CHART, image_signature=record["image_signature"],
            verification=dict(training_stars=40, holdout_stars=12, holdout_median_px=1., holdout_p95_px=3.))
        self.assertTrue(reference_actions.apply(self.session, actions.capture(self.session), record))
        captured = actions.capture(self.session)
        record = captured[2]["meteorcraft_ui"]["selected_reference"]
        identity = stitch_meteor.base_identity(record, record["external_chart"], [record["image_signature"]])
        project = deepcopy(captured[2])
        backend = RelativeBackend(self.session._backend)
        for source in project["sources"]:
            row = next(r for r in self.rows if r["path"] == Path(source["path"]).name)
            model = deepcopy(row["stitch_alignment"])
            model.update(chart=record["external_chart"], base_identity=identity)
            source.update(stitch_alignment=model, binding=backend.project.binding(source["path"], record["image"]),
                          calibration=dict(mode="stitch_spherical"), status="星点已核对",
                          metrics=dict(holdout_stars=5, holdout_p95_px=2.5))
        actions.apply(self.session, captured, project)

    def solve(self):
        captured = actions.capture(self.session)
        project, deps, outcomes = actions.solve(self.session, captured, None, lambda: False)
        actions.apply(self.session, captured, project, deps)
        return outcomes

    def candidates(self):
        return {Path(s["path"]).name: s["stitch_alignment"]["candidates"][0] for s in self.session.project["sources"]
                if s.get("stitch_alignment")}

    def radiant(self):
        return self.session.project["meteorcraft_ui"].get("meteor_radiant")


class SelectionFlowTests(Flow):
    def test_solve_stores_the_radiant_and_selects_members_across_a_reopen(self):
        self.solve()
        self.assertTrue(self.radiant()["found"], self.radiant())
        self.assertEqual(self.radiant()["base"], self.session.project["meteorcraft_ui"]
                         ["selected_reference"]["image_signature"])
        decisions = [item["decision"] for _, item in sorted(self.candidates().items())]
        self.assertEqual(decisions, ["accepted"] * 8 + ["rejected"] * 2)
        self.session.save()
        path = self.session.path
        self.session.close()
        self.session.open(path)
        self.assertEqual(self.radiant()["inliers"], 8)
        self.assertEqual(self.candidates()["f00.tif"]["radiant_id"], 1)

    def test_a_toggle_is_undoable_and_outlives_the_next_radiant_run(self):
        self.solve()
        source = next(s for s in self.session.project["sources"] if s["path"].endswith("f00.tif"))
        actions.set_candidate_selected(self.session, actions.capture(self.session), source["id"],
                                       "candidate-1", False)
        chosen = self.candidates()["f00.tif"]
        self.assertEqual((chosen["decision"], chosen["manual"], "auto" in chosen), ("rejected", True, False))
        self.assertTrue(self.session.history_step())
        undone = self.candidates()["f00.tif"]
        self.assertEqual((undone["decision"], undone.get("manual"), undone.get("auto")), ("accepted", None, True))
        self.assertTrue(self.session.history_step(redo=True))
        self.solve()
        self.assertEqual(self.candidates()["f00.tif"]["decision"], "rejected")
        with self.assertRaises(Exception):
            actions.set_candidate_selected(self.session, actions.capture(self.session), source["id"], "gone", True)

    def test_an_outline_the_renderer_cannot_draw_cannot_be_ticked(self):
        self.solve()
        source = next(s for s in self.session.project["sources"] if s["path"].endswith("f09.tif"))
        with patch.object(stitch_meteor_layer, "projected_regions", side_effect=ValueError("投影奇点")), \
                self.assertRaisesRegex(Exception, "投影奇点"):
            actions.set_candidate_selected(self.session, actions.capture(self.session), source["id"],
                                           "candidate-1", True)
        self.assertEqual(self.candidates()["f09.tif"]["decision"], "rejected")

    def test_a_resolved_frame_gets_the_users_decision_back(self):
        self.solve()
        source = next(s for s in self.session.project["sources"] if s["path"].endswith("f01.tif"))
        actions.set_candidate_selected(self.session, actions.capture(self.session), source["id"],
                                       "candidate-1", False)
        model = deepcopy(next(s for s in self.session.project["sources"] if s["id"] == source["id"])
                         ["stitch_alignment"])
        captured = actions.capture(self.session)
        project = deepcopy(captured[2])
        target = next(s for s in project["sources"] if s["id"] == source["id"])
        target["calibration"] = dict(mode="stale")  # forces a fresh solve of this frame
        fresh = [{k: model["candidates"][0][k] for k in ("id", "source", "target")}]
        chart = model["chart"]
        with patch.object(external_panorama, "solve", return_value=(model, dict(holdout_stars=5, holdout_p95_px=1.),
                                                                     chart)), \
                patch.object(actions, "_detect_for_stitch", return_value=fresh):
            project, deps, outcomes = actions.solve(self.session, (captured[0], captured[1], project), None,
                                                    lambda: False)
        row = next(s for s in project["sources"] if s["id"] == source["id"])["stitch_alignment"]["candidates"][0]
        self.assertEqual((row["decision"], row["manual"]), ("rejected", True))

    def test_a_failed_frame_takes_no_part(self):
        captured = actions.capture(self.session)
        project = deepcopy(captured[2])
        project["sources"][0].update(status="待处理", error="没有共同星点")
        project["sources"][0]["calibration"] = dict(mode="stale")
        with patch.object(external_panorama, "solve", side_effect=ValueError("没有共同星点")):
            project, _, _ = actions.solve(self.session, (captured[0], captured[1], project), None, lambda: False)
        self.assertEqual(project["meteorcraft_ui"]["meteor_radiant"]["candidates"], 9)

    def test_list_text_for_every_kind_of_outcome(self):
        radiant = dict(found=True, ra_deg=1., dec_deg=-2., sigma_deg=[.1, .1], inliers=8, candidates=10, p99=4,
                       antipode=[181., 2.])
        self.assertEqual(len(meteor_lists.radiant_summary(radiant).splitlines()), 3)
        self.assertIn("无交点", meteor_lists.radiant_summary(dict(found=False, reason="无交点")))
        for item, word in ((dict(star_trail=True), "恒星"), (dict(radiant_id=2, radiant_distance_deg=1.), "辐射点 2 成员"),
                           (dict(radiant_distance_deg=20.), "偶现"), (dict(), "人工")):
            self.assertIn(word, meteor_lists._reason(dict(item, target=[1]), True))
        self.assertIn("之外", meteor_lists._reason(dict(radiant_id=1, radiant_distance_deg=.4, auto=True, decision="rejected"), True))
        old = dict(found=True)  # saved before radiants were listed
        outside = dict(radiant_id=1, radiant_distance_deg=.4, auto=True, decision="rejected")
        frames = {"a": dict(path="a.tif", stitch_alignment=dict(candidates=[dict(outside, id="c", target=[1])]))}
        row = meteor_lists.candidate_rows(frames, old)[0]
        self.assertEqual((row[3], "之外" in row[4]), ("ok", True))
        rows = meteor_lists.frame_rows({"a": dict(path="a.tif", meteor_enabled=False),
                                        "b": dict(path="b.tif", status="待处理", error="没有共同星点"),
                                        "c": dict(path="c.tif")})
        self.assertEqual([row[2:4] for row in rows], [(False, "neutral"), (True, "warning"), (True, "neutral")])
        self.assertEqual(rows[1][4], "没有共同星点")


class NotMeteorFlowTests(Flow):
    def setUp(self):
        super().setUp()
        project = deepcopy(self.session.project)
        source = next(s for s in project["sources"] if s["path"].endswith("f00.tif"))
        source["stitch_alignment"]["candidates"][0]["smear"] = True
        captured = actions.capture(self.session)
        actions.apply(self.session, captured, project)
        self.solve()

    def test_rejected_on_the_stored_project_and_a_tick_is_remembered(self):
        item = self.candidates()["f00.tif"]
        self.assertEqual((item["not_meteor"], item["decision"]), ("star_smear", "rejected"))
        actions.set_candidate_selected(self.session, actions.capture(self.session),
                                       self.source_id("f00.tif"), item["id"], True)
        self.solve()
        self.session.save()
        path = self.session.path
        self.session.close()
        self.session.open(path)
        item = self.candidates()["f00.tif"]
        self.assertEqual((item["not_meteor"], item["decision"], item["manual"]), ("star_smear", "accepted", True))

    def source_id(self, name):
        return next(s["id"] for s in self.session.project["sources"] if s["path"].endswith(name))

    def test_candidates_saved_without_a_verdict_are_checked_on_the_next_run(self):
        item = self.candidates()["f01.tif"]
        self.assertEqual((item["smear"], item["blinks"]), (False, False))

    def test_rows_are_split_and_keep_their_numbers(self):
        sources_ = {s["id"]: s for s in self.session.project["sources"]}
        meteors = meteor_lists.candidate_rows(sources_, self.radiant())
        others = meteor_lists.candidate_rows(sources_, self.radiant(), not_meteors=True)
        self.assertEqual((len(meteors), len(others)), (9, 1))
        _, text, checked, _, tip = others[0]
        self.assertEqual((text, checked), ("f00.tif · #1 · 星点拖影", False))
        self.assertIn("非流星", tip)


class UserRadiantFlowTests(Flow):
    def set(self, changes):
        captured = actions.capture(self.session)
        project, deps = actions.set_radiant(self.session, captured, changes)
        with self.session.edit():
            actions.apply(self.session, captured, project, deps)

    def decisions(self):
        return [item["decision"] for _, item in sorted(self.candidates().items())]

    def test_a_typed_radiant_outlives_alignment_runs_until_reset(self):
        self.solve()
        automatic = self.radiant()
        self.set({"user": [20., -60.]})
        self.assertEqual((self.radiant()["ra_deg"], self.radiant()["inliers"]), (20., 1))
        self.assertEqual(self.decisions().count("accepted"), 1)  # one trail happens to point there
        self.solve()
        self.assertEqual(self.radiant()["user"], [20., -60.])
        self.assertEqual(self.decisions().count("accepted"), 1)  # one trail happens to point there
        self.assertTrue(self.session.history_step())  # the solve changed nothing, so this undoes the setting
        self.assertEqual(self.radiant(), automatic)
        self.assertEqual(self.decisions(), ["accepted"] * 8 + ["rejected"] * 2)
        self.assertTrue(self.session.history_step(redo=True))
        self.set({"user": None})
        self.assertNotIn("user", self.radiant())
        self.assertEqual(self.decisions(), ["accepted"] * 8 + ["rejected"] * 2)

    def realign(self):
        """Solve with one frame's alignment stale, so it is aligned afresh on the same base."""
        captured = actions.capture(self.session)
        project = deepcopy(captured[2])
        source = next(s for s in project["sources"] if s["path"].endswith("f01.tif"))
        model = deepcopy(source["stitch_alignment"])
        fresh = [{k: model["candidates"][0][k] for k in ("id", "source", "target")}]
        source["calibration"] = dict(mode="stale")
        with patch.object(external_panorama, "solve", return_value=(model, dict(holdout_stars=5, holdout_p95_px=1.),
                                                                     model["chart"])) as solve, \
                patch.object(actions, "_detect_for_stitch", return_value=fresh):
            project, deps, _ = actions.solve(self.session, (captured[0], captured[1], project), None, lambda: False)
        solve.assert_called_once()
        actions.apply(self.session, captured, project, deps)

    def test_a_typed_radiant_stays_when_the_same_base_is_realigned(self):
        self.solve()
        self.set({"user": [20., -60.]})
        self.realign()
        self.assertEqual((self.radiant()["user"], self.radiant()["inliers"]), ([20., -60.], 1))
        self.assertEqual(self.decisions().count("accepted"), 1)

    def test_another_base_drops_the_typed_radiant(self):
        self.solve()
        self.set({"user": [20., -60.]})
        self.use_base("other.tif", 1)
        with self.assertLogs(actions.__name__, "INFO") as logs:
            self.solve()
        self.assertIn("base changed", "\n".join(logs.output))
        self.assertNotIn("user", self.radiant())
        self.assertEqual(self.radiant()["base"], self.session.project["meteorcraft_ui"]
                         ["selected_reference"]["image_signature"])
        self.assertEqual(self.decisions(), ["accepted"] * 8 + ["rejected"] * 2)

    def test_a_choice_on_a_new_base_takes_nothing_from_the_old_one(self):
        self.solve()
        self.set({"prefer": self.radiant()["antipode"]})
        self.use_base("other.tif", 1)
        self.set({"user": [20., -60.]})
        self.assertNotIn("prefer", self.radiant())
        self.solve()  # typed on this base before any alignment run, so it stays
        self.assertEqual(self.radiant()["user"], [20., -60.])
        self.use_base("third.tif", 2)
        self.solve()
        self.assertNotIn("user", self.radiant())

    def test_the_antipode_pick_is_saved(self):
        self.solve()
        first, other = [self.radiant()[k] for k in ("ra_deg", "dec_deg")], self.radiant()["antipode"]
        self.set({"prefer": other})
        self.session.save()
        path = self.session.path
        self.session.close()
        self.session.open(path)
        self.solve()
        self.assertEqual([self.radiant()[k] for k in ("ra_deg", "dec_deg")], other)
        self.assertEqual(self.radiant()["antipode"], first)


class SameMeteorRowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_both_rows_say_so_and_nothing_else_changes(self):
        outline = [[100, 100], [500, 300], [496, 308], [96, 108]]
        frames = {number: {"path": f"D:/frames/DSC_{number}.tif", "stitch_alignment": {
            "chart": {"size": [6048, 4024]},
            "candidates": [{"id": "c", "source": outline, "target": outline, "decision": decision}]}}
            for number, decision in (("2194", "accepted"), ("7001", "rejected"))}
        before = repr(frames)
        rule = partial(meteor_lists.same_meteors, camera_of={"D:/frames/DSC_2194.tif": ["A"],
                       "D:/frames/DSC_7001.tif": ["B"]}.get, time_of=lambda path: None)
        lists = meteor_lists.MeteorLists()
        self.addCleanup(lists.deleteLater)
        with patch.object(meteor_lists, "same_meteors", rule), patch.object(lists.candidates, "set_rows") as shown:
            lists.refresh(frames, frames, None)
        rows = shown.call_args[0][0]
        self.assertEqual([row[1] for row in rows], [
            "DSC_2194.tif · #1\n" + tr("与 {name} 为同一流星", name="DSC_7001"),
            "DSC_7001.tif · #1\n" + tr("与 {name} 为同一流星", name="DSC_2194")])
        self.assertEqual([row[2] for row in rows], [True, False])
        self.assertIn(tr("另一台相机也拍到了这条流星。此标记不会改变勾选；若两条都勾选，合成图中可能出现轻微重影。"), rows[0][4])
        self.assertEqual(repr(frames), before)


class WindowFlow(Flow):
    """The solved project shown on the real window."""

    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        super().setUp()
        self.solve()
        self.window = MainWindow()
        self.controller = ProjectController(self.session, self.window)
        self.addCleanup(self.close)
        self.controller.recovery._timer.stop()
        self.controller.reference_actions.sky_masks.request = lambda *args, **kwargs: None
        self.controller._refresh()
        self.page = self.window._meteors
        self.lists = self.page.inspector.lists

    def close(self):
        self.controller.reference_actions.sky_masks.stop()
        self.window.allow_close = True
        self.window.close()
        self.window.deleteLater()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)

    def item(self, widget, name):
        return next(widget.item(i) for i in range(widget.count()) if name in widget.item(i).text())

    def finish(self):
        for _ in range(3000):
            if self.controller.relative_tools.worker is None:
                return
            QTest.qWait(10)
        self.fail("radiant worker did not finish")


class PageTests(WindowFlow):
    """The inspector's checklists on the real window."""

    def test_members_are_green_and_ticking_changes_the_project(self):
        self.assertIn("成员 8 条", self.lists.summary.text())
        self.assertEqual(self.lists.candidates.count(), 10)
        member, sporadic = self.item(self.lists.candidates, "f00"), self.item(self.lists.candidates, "f09")
        self.assertEqual((member.checkState(), member.data(QtCore.Qt.UserRole + 1)), (QtCore.Qt.Checked, "ok"))
        self.assertEqual((sporadic.checkState(), sporadic.data(QtCore.Qt.UserRole + 1)),
                         (QtCore.Qt.Unchecked, "neutral"))
        self.assertIn("偶现流星", sporadic.toolTip())
        sporadic.setCheckState(QtCore.Qt.Checked)
        self.assertEqual(self.candidates()["f09.tif"]["decision"], "accepted")
        self.assertIn("手动选择", self.item(self.lists.candidates, "f09").toolTip())

    def test_not_meteors_have_their_own_section_and_can_be_ticked(self):
        self.assertFalse(self.lists.not_meteors.isVisibleTo(self.lists))
        project = deepcopy(self.session.project)
        source = next(s for s in project["sources"] if s["path"].endswith("f09.tif"))
        source["stitch_alignment"]["candidates"][0]["not_meteor"] = "satellite"
        self.page.set_project(project)
        self.assertTrue(self.lists.not_meteors.isVisibleTo(self.lists))
        self.assertEqual((self.lists.candidates.count(), self.lists.not_meteors.count()), (9, 1))
        self.item(self.lists.not_meteors, "卫星").setCheckState(QtCore.Qt.Checked)
        self.assertEqual(self.candidates()["f09.tif"]["decision"], "accepted")

    def test_ticking_a_new_hand_added_meteor_opens_the_review_instead(self):
        project = deepcopy(self.session.project)
        source = next(s for s in project["sources"] if s["path"].endswith("f09.tif"))
        source["stitch_alignment"]["candidates"][0].update(id="manual:0", decision="pending")
        self.page.set_project(project)
        asked, ticked = [], []
        self.page.stitch_review_requested.disconnect()
        self.page.stitch_selection_requested.disconnect()
        self.page.stitch_review_requested.connect(lambda *row: asked.append(row))
        self.page.stitch_selection_requested.connect(lambda *row: ticked.append(row))
        item = self.item(self.lists.candidates, "f09")
        item.setCheckState(QtCore.Qt.Checked)
        self.assertEqual((asked, ticked), ([(source["id"], "manual:0")], []))
        self.assertEqual(self.item(self.lists.candidates, "f09").checkState(), QtCore.Qt.Unchecked)

    def test_the_review_opened_from_the_list_renders_through_the_app(self):
        captured = actions.capture(self.session)
        project = deepcopy(captured[2])
        source = next(s for s in project["sources"] if s["path"].endswith("f09.tif"))
        source["stitch_alignment"]["candidates"][0].update(id="manual:0", decision="pending")
        actions.apply(self.session, captured, project)
        self.controller._refresh()
        opened, calls = [], []

        class Dialog:
            def exec_(self):
                return 0

            def deleteLater(self):
                pass

        def warm_up(*args):
            calls.append("warm")
            worker = opened_preview[0]
            cancelled = Event()
            cancelled.set()
            with self.assertRaises(InterruptedError):
                worker(source["id"], [], "manual:0", cancelled.is_set)

        opened_preview = []

        def init(dialog, parent, backend, reference, target, load, commit, state, preview, warm):
            opened.append(target)
            opened_preview.append(preview)
            warm(lambda: False)
            preview(source["id"], [], "manual:0", lambda: False)

        Dialog.__init__ = init
        with patch.object(relative_dialogs, "StitchReviewDialog", Dialog), \
                patch.object(stitch_meteor_layer, "warm_region_preview", warm_up), \
                patch.object(stitch_meteor_layer, "region_preview", lambda *args: calls.append(args[3])):
            self.item(self.lists.candidates, "f09").setCheckState(QtCore.Qt.Checked)
        self.assertEqual((opened, calls), ([(source["id"], "manual:0")], ["warm", "manual:0"]))

    def test_a_refused_tick_is_taken_back(self):
        self.controller.busy = True
        self.item(self.lists.candidates, "f00").setCheckState(QtCore.Qt.Unchecked)
        self.assertEqual(self.item(self.lists.candidates, "f00").checkState(), QtCore.Qt.Checked)
        self.assertEqual(self.candidates()["f00.tif"]["decision"], "accepted")
        self.controller.busy = False

    def test_a_disabled_frame_stays_listed_and_can_come_back(self):
        frame = self.lists.frames.topLevelItem(0).child(0)
        self.assertIn("P95 2.5 px", frame.text(0))
        frame.setCheckState(0, QtCore.Qt.Unchecked)
        self.assertEqual(self.lists.frames.count(), 10)
        self.assertEqual(self.lists.candidates.count(), 9)
        frame.setCheckState(0, QtCore.Qt.Checked)
        self.assertEqual(self.lists.candidates.count(), 10)
        self.assertEqual(self.candidates()["f00.tif"]["decision"], "accepted")

    def test_retry_asks_for_alignment_only_when_a_frame_failed(self):
        self.assertTrue(self.lists.retry.isHidden())
        project = deepcopy(self.session.project)
        project["sources"][0].update(status="待处理", error="没有共同星点")
        project["sources"][0].pop("stitch_alignment")
        self.page.set_project(project)
        self.assertFalse(self.lists.retry.isHidden())
        requested = []
        self.page.alignment_requested.disconnect()
        self.page.alignment_requested.connect(lambda: requested.append(True))
        self.lists.retry.click()
        self.assertEqual(requested, [True])

    def test_a_failed_frame_does_not_hide_the_way_to_export(self):
        project = deepcopy(self.session.project)
        project["sources"][0].update(status="待处理", error="没有共同星点")
        project["sources"][0].pop("stitch_alignment")
        self.page.set_project(project)
        self.assertGreater(self.page.stitch_review_state()[4], 0)
        text, hint, _ = self.page._stitch_step()
        self.assertNotEqual(text, "重试失败照片")
        self.assertIn("对齐失败", hint)

    def test_radiant_controls_recompute_in_the_background(self):
        self.assertTrue(self.lists.automatic.isHidden())
        self.assertFalse(self.lists.use_antipode.isHidden())
        self.assertAlmostEqual(self.lists.ra.value(), self.radiant()["ra_deg"], delta=.01)
        self.lists.ra.setValue(20)
        self.page.set_project(self.session.project)  # a refresh keeps what is being typed
        self.assertEqual(self.lists.ra.value(), 20)
        self.lists.dec.setValue(-60)
        self.lists.set_position.click()
        self.finish()
        self.assertEqual(self.radiant()["user"], [20., -60.])
        self.assertIn("手动设置", self.lists.summary.text())
        self.assertIn("⚠ 只有 1 条轨迹与此辐射点相符（至少 5 条才算可信）", self.lists.summary.text())
        self.assertFalse(self.lists.automatic.isHidden())
        self.assertEqual(self.item(self.lists.candidates, "f00").checkState(), QtCore.Qt.Unchecked)
        self.lists.automatic.click()
        self.finish()
        self.assertNotIn("user", self.radiant())
        other = self.radiant()["antipode"]
        self.lists.use_antipode.click()
        self.finish()
        self.assertEqual(self.radiant()["prefer"], other)
        self.assertIn("按你的选择", self.lists.summary.text())

    def test_a_strong_typed_radiant_has_no_warning_and_a_new_base_returns_to_automatic(self):
        self.lists.set_position.click()  # the fields hold the automatic radiant
        self.finish()
        self.assertIn("user", self.radiant())
        self.assertNotIn("才算可信", self.lists.summary.text())
        self.use_base("other.tif", 1)
        self.controller._refresh()
        self.assertTrue(self.lists.automatic.isHidden())
        self.assertTrue(self.lists.summary.isHidden())
        self.solve()
        self.controller._refresh()
        self.assertNotIn("user", self.radiant())
        self.assertTrue(self.lists.automatic.isHidden())
        self.assertNotIn("手动设置", self.lists.summary.text())


class RadiantListFlowTests(WindowFlow):
    """Two showers on the real window: f frames the main one, g frames mostly a second."""

    def make_rows(self):
        return two_showers()

    def accepted(self):
        return {name for name, item in self.candidates().items() if item["decision"] == "accepted"}

    def members(self, number):
        """The selectable members: those of this radiant that fall on the base."""
        model = self.session.project["sources"][0]["stitch_alignment"]
        return {name for name, item in self.candidates().items()
                if item.get("radiant_id") == number and meteor_radiant._visible(item, model, model["chart"])}

    def tick(self, row, on):
        self.lists.radiants.list.item(row).setCheckState(QtCore.Qt.Checked if on else QtCore.Qt.Unchecked)

    def states(self):
        rows = self.lists.radiants.list
        return [rows.item(i).checkState() == QtCore.Qt.Checked for i in range(rows.count())]

    def test_the_card_lists_every_radiant_and_a_tick_rebuilds_the_preview(self):
        main, second = self.members(1), self.members(2)
        self.assertGreaterEqual(len(second), 4)
        self.assertFalse(self.lists.radiants.isHidden())
        count = self.radiant()["radiants"][1]["inliers"]
        self.assertIn(f"辐射点 2 · {count} 条", self.lists.radiants.list.item(1).text())
        self.assertEqual((self.states(), self.accepted()), ([True, False], main))
        before = self.page._composite_stamp
        with patch.object(self.page, "_schedule_preview") as rebuild:
            self.tick(1, True)
        rebuild.assert_called()
        self.assertNotEqual(self.page._composite_stamp, before)
        self.assertEqual((self.states(), self.accepted()), ([True, True], main | second))
        self.tick(0, False)
        self.assertEqual((self.states(), self.accepted()), ([False, True], second))
        self.assertIn("该辐射点未勾选", self.item(self.lists.candidates, "f00").toolTip())
        self.assertTrue(self.session.history_step())  # one tick is one step, decisions and tick together
        self.assertEqual(([row["ticked"] for row in self.radiant()["radiants"]], self.accepted()),
                         ([True, True], main | second))

    def test_a_manual_choice_outlives_radiant_ticks(self):
        out, kept = sorted(self.members(1))[0], sorted(self.members(2))[0]
        self.item(self.lists.candidates, out[:-4]).setCheckState(QtCore.Qt.Unchecked)
        self.item(self.lists.candidates, kept[:-4]).setCheckState(QtCore.Qt.Checked)
        self.tick(0, False)
        self.assertEqual(self.accepted(), {kept})
        self.tick(0, True)
        self.assertEqual(self.accepted(), (self.members(1) - {out}) | {kept})

    def test_ticks_survive_a_solve_and_reopen_but_not_another_base(self):
        main = self.members(1)
        self.tick(1, True)
        self.tick(0, False)
        self.session.save()
        path = self.session.path
        self.session.close()
        self.session.open(path)
        self.solve()
        self.assertEqual(([r["ticked"] for r in self.radiant()["radiants"]], self.accepted()),
                         ([False, True], self.members(2)))
        self.use_base("other.tif", 1)
        self.solve()
        self.assertEqual(self.accepted(), main)
        self.assertNotIn("ticks", self.radiant())

    def test_typing_a_radiant_selects_it_even_after_it_was_unticked(self):
        first, main = self.radiant()["radiants"][0], self.members(1)
        self.tick(0, False)
        self.lists.set_position.click()  # the fields hold the main radiant
        self.finish()
        self.assertEqual(self.radiant()["user"], [round(first["ra_deg"], 2), round(first["dec_deg"], 2)])
        self.assertIn("手动设置", self.lists.radiants.list.item(0).text())
        self.assertEqual((self.states()[0], self.accepted()), (True, main))

    def test_a_refused_radiant_tick_is_taken_back(self):
        main = self.members(1)
        self.controller.busy = True
        self.tick(1, True)
        self.controller.busy = False
        self.assertEqual((self.states(), self.accepted()), ([True, False], main))


if __name__ == "__main__":
    unittest.main()
