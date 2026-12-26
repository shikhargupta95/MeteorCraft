"""Radiant selection through a real project session: solve, store, toggle, undo, reopen, UI lists."""
import os
import sys
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import tifffile
from PIL import ImageCms

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from meteor_align import external_panorama, meteor_radiant, stitch_meteor
from meteorcraft_ui.application import reference_actions, relative_tools as actions
from meteorcraft_ui.application.session import ProjectSession
from meteorcraft_ui.backend.relative_tools import RelativeBackend

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
from test_meteor_radiant import CHART, SIZE, sources as synthetic  # noqa: E402


class Flow(unittest.TestCase):
    """A project whose frames are already aligned to an external base, so solve() only reviews them."""

    def setUp(self):
        root = Path(__file__).resolve().parents[2]
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.session = ProjectSession(root)
        self.session.create("radiant", self.folder)
        self.addCleanup(lambda: self.session.close())
        profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        base = self.folder / "base.tif"
        tifffile.imwrite(base, np.zeros((SIZE[1], SIZE[0], 3), np.uint8), photometric="rgb",
                         compression="zlib", iccprofile=profile)
        self.rows = synthetic(8, 2)
        files = []
        for row in self.rows:
            files.append(self.folder / row["path"])
            tifffile.imwrite(files[-1], np.full((32, 48, 3), len(files), np.uint8), photometric="rgb",
                             iccprofile=profile)
        token = actions.capture(self.session)[0]
        self.session.apply_material_import(self.session.scan_materials(files), "meteor", token)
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


if __name__ == "__main__":
    unittest.main()
