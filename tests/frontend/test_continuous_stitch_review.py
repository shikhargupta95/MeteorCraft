"""Exercise continuous candidate review with real Qt controls and a TIFF crop."""
import os
import time
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import tifffile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt5 import QtGui, QtWidgets as W
from PyQt5.QtCore import QCoreApplication, QEvent
from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui.relative_tools import (
    ExportDialog, GroupDialog, RelativePreviewDialog, StarPairsDialog, StitchReviewDialog, _StitchReviewPhoto)
from tests.tempcache import cache_root


def dispose_windows():
    # Closed windows kept alive by the test case are destroyed in arbitrary order at exit and can crash Qt.
    for widget in W.QApplication.topLevelWidgets():
        widget.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)


class ContinuousReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = W.QApplication.instance() or W.QApplication([])

    def setUp(self):
        self.addCleanup(dispose_windows)  # registered first, so it runs after the dialogs close
        folder = TemporaryDirectory(dir=cache_root())
        self.addCleanup(folder.cleanup)
        path = Path(folder.name) / "source.tif"
        pixels = np.zeros((64, 64, 3), np.uint8)
        tifffile.imwrite(path, pixels, photometric="rgb")
        backend = SimpleNamespace(project=SimpleNamespace(
            read_preview=lambda _: (pixels, (64, 64)), display_rgb=lambda image: image))
        self.sources = {}
        for key, names in (("A", ("1", "2")), ("B", ("1",))):
            rows = [dict(id=name, source=[[5, 5], [21, 5], [21, 8], [5, 8]]) for name in names]
            self.sources[key] = dict(id=key, path=str(path), metrics=dict(holdout_stars=12, holdout_p95_px=1),
                                     stitch_alignment=dict(camera=dict(size=[64, 64]), holdout=[], candidates=rows))

        def commit(key, rows):
            self.sources[key]["stitch_alignment"]["candidates"] = deepcopy(rows)

        def state():
            pending = [(k, r["id"]) for k, s in self.sources.items() for r in s["stitch_alignment"]["candidates"]
                       if r.get("decision", "pending") == "pending"]
            return pending, [], [], [], 0

        self.commit = Mock(side_effect=commit)
        self.dialog = StitchReviewDialog(None, backend, path, ("A", "2"), self.sources.__getitem__, self.commit, state)
        self.dialog.show()
        self.addCleanup(self.dialog.close)

    def test_photo_tabs_show_evidence_outlines_and_render_previews(self):
        source = deepcopy(self.sources["A"])
        source["stitch_alignment"].update(
            holdout=[dict(target=[10, 10], predicted=[11, 10])])
        source["stitch_alignment"]["candidates"][0].update(
            local_status="nearby", nearest_distance_px=3.0, nearest_error_px=0.5)
        source["stitch_alignment"]["candidates"][1]["decision"] = "rejected"
        answers = iter([(np.zeros((8, 8, 4), np.uint8), True), (np.zeros((8, 8, 4), np.uint8), False)])

        def render(source_id, rows, candidate_id, cancelled):
            return next(answers)

        base = QtGui.QImage(64, 64, QtGui.QImage.Format_RGB32)
        base.fill(0)
        photo = _StitchReviewPhoto(source, "1", base, (64, 64), render)
        self.addCleanup(photo.close)
        self.addCleanup(photo.preview.stop)
        self.assertTrue(any("3.0 px" in text.text() for text in photo.findChildren(W.QLabel)))
        with patch("meteor_align.stitch_meteor.forward", return_value=np.array([[1., 1], [9, 1], [9, 9]])) as forward:
            photo.tabs.setCurrentWidget(photo.view)
        self.assertEqual(forward.call_count, 1)  # the rejected trail is not drawn
        shown = []
        photo.preview.shown.connect(shown.append)
        for candidate in ("1", "2"):
            photo.editor.choice.setCurrentText(candidate)
            photo.tabs.setCurrentWidget(photo.preview)
            photo.show_preview()
            self.wait(lambda: len(shown) == int(candidate))
            status = photo.preview.status.text()
            self.assertEqual("遮挡" in status, candidate == "1")
        photo.show_preview()  # unchanged scene is not rendered again
        self.assertEqual(len(shown), 2)

    def test_star_pairs_alternate_snap_undo_and_fit_on_the_chart(self):
        preview = np.zeros((64, 64, 3), np.uint8)
        stars = np.array([[10., 10.]])
        backend = SimpleNamespace(core=None, manual=None, project=SimpleNamespace(display_rgb=lambda image: image))
        payload = ([(preview, (64, 64), stars)] * 2, ["binding"])
        dialog = StarPairsDialog(None, backend, {"id": "a"}, payload, chart=object())
        self.addCleanup(dialog.close)
        dialog._pick(1, [1., 1.])
        self.assertEqual(dialog.points, [[], []])
        dialog._pick(0, [12., 11.])
        dialog._pick(0, [1., 1.])
        self.assertEqual(dialog.points, [[[10., 10.]], []])
        dialog.snap.setChecked(False)
        dialog._pick(1, [30., 30.])
        dialog._undo()
        self.assertEqual(dialog.points, [[], []])
        dialog._pick(0, [12., 11.])
        dialog._pick(1, [30., 30.])
        metrics = dict(residuals_px=[0.25], holdout_stars=3, holdout_p95_px=0.5)
        with patch("meteor_align.stitch_meteor.manual_fit", return_value=({"fit": 1}, metrics)):
            dialog._fit()
        self.assertTrue(dialog.adopt.isEnabled())
        self.assertEqual(dialog.table.item(0, 2).text(), "0.25")
        with patch("meteor_align.stitch_meteor.manual_fit", side_effect=ValueError("星点不足")):
            dialog._fit()
        self.assertFalse(dialog.adopt.isEnabled())
        self.assertEqual(dialog.status.text(), "星点不足")
        dialog._reset()
        self.assertEqual(dialog.points, [[], []])

    def test_group_export_and_preview_dialogs(self):
        group = GroupDialog(None, {"name": "g", "anchor_id": "b"}, [{"id": "a"}, {"id": "b"}])
        self.assertEqual(group.values(), {"name": "g", "camera": "", "lens": "", "position": "", "anchor_id": "b"})
        preview = RelativePreviewDialog(None, "preview", np.zeros((8, 8, 3), np.uint8), ["a"])
        self.assertTrue(any("1" in text.text() for text in preview.findChildren(W.QLabel)))
        export = ExportDialog(None, ((64, 64), None, [({"id": "a"}, "clipped", "ok")]))
        self.assertFalse(export.findChild(W.QPlainTextEdit).toPlainText() == "")
        confirm = next(button for button in export.findChildren(W.QPushButton) if "文件夹" in button.text())
        self.assertFalse(confirm.isEnabled())
        export.clip.setChecked(True)
        self.assertTrue(confirm.isEnabled())
        for dialog in (group, preview, export):
            dialog.close()

    def wait(self, ready):
        deadline = time.monotonic() + 20
        while not ready():
            self.assertLess(time.monotonic(), deadline)
            self.app.processEvents()
            time.sleep(.005)

    def test_stored_status_follows_the_selected_language(self):
        from PyQt5.QtGui import QImage
        from meteorcraft_ui.ui.relative_tools import _StitchReviewPhoto
        source = deepcopy(self.sources["B"])
        source["stitch_alignment"]["candidates"][0]["local_status"] = "附近有核对星"
        for code, text in (("zh", "附近有核对星"), ("en", "Held-out stars nearby")):
            with self.subTest(code), patch.dict(os.environ, METEOR_LANG=code):
                page = _StitchReviewPhoto(source, "1", QImage(64, 64, QImage.Format_RGB888), (64, 64))
                self.addCleanup(page.close)
                self.assertIn(f"1 · {text}", [item.text() for item in page.findChildren(W.QLabel)])

    def test_visit_order_dirty_back_and_finish(self):
        d = self.dialog
        self.assertFalse(d.previous.isEnabled())
        self.assertEqual(d.primary.text(), "应用并检查下一条")
        d.editor.handles[0].setPos(d.editor.handles[0].x() + 1, d.editor.handles[0].y())
        d.editor.decide("accepted")
        outline = deepcopy(d.editor.rows[1]["outline"])
        d.primary.click()
        self.assertEqual(d.target, ("A", "1"))
        d.editor.decide("rejected")
        for answer in (W.QMessageBox.Cancel, W.QMessageBox.Discard):
            with patch.object(W.QMessageBox, "exec_", return_value=answer):
                d.previous.click()
            if answer == W.QMessageBox.Cancel:
                self.assertEqual(d.target, ("A", "1"))
                self.assertEqual(d.editor.rows[0]["decision"], "rejected")
        self.assertEqual(self.commit.call_count, 1)
        self.assertEqual(d.target, ("A", "2"))
        self.assertEqual(d.editor.rows[1]["decision"], "accepted")
        self.assertEqual(d.editor.rows[1]["outline"], outline)
        self.assertNotIn("decision", d.editor.rows[0])
        d.primary.click()
        d.editor.decide("rejected")
        d.primary.click()
        self.assertEqual(d.target, ("B", "1"))
        self.assertEqual(d.primary.text(), "应用并完成检查")
        d.primary.click()
        self.assertTrue(d.isVisible())
        self.assertIn("仍待确认", d.message.text())
        d.editor.decide("accepted")
        d.primary.click()
        self.assertEqual(d.result(), W.QDialog.Accepted)
        self.assertTrue(d.group_complete)

    def test_failed_commit_stays_on_current_edit_and_can_retry(self):
        d = self.dialog
        persist = self.commit.side_effect
        self.commit.side_effect = ValueError("工程已变化")
        d.editor.decide("accepted")
        d.primary.click()
        self.assertTrue(d.isVisible())
        self.assertEqual(d.target, ("A", "2"))
        self.assertEqual(d.editor.rows[1]["decision"], "accepted")
        self.assertNotIn("decision", self.sources["A"]["stitch_alignment"]["candidates"][1])
        self.assertFalse(d.previous.isEnabled())
        self.assertIn("工程已变化", d.message.text())
        self.commit.side_effect = persist
        d.primary.click()
        self.assertEqual(d.target, ("A", "1"))

    def test_pending_or_edited_candidate_cannot_advance_with_other_work(self):
        d = self.dialog
        d.primary.click()
        self.assertEqual(d.target, ("A", "2"))
        self.assertFalse(d.previous.isEnabled())
        self.assertIn("仍待确认", d.message.text())
        self.commit.assert_not_called()
        d.editor.decide("accepted")
        d.primary.click()
        self.assertEqual(d.target, ("A", "1"))
        d.editor.decide("rejected")
        handle = d.editor.handles[0]
        handle.setPos(handle.x() + 1, handle.y())
        outline = deepcopy(d.editor.rows[0]["outline"])
        d.primary.click()
        self.assertEqual(d.target, ("A", "1"))
        self.assertEqual(d.editor.rows[0]["outline"], outline)
        self.assertEqual(d.editor.rows[0]["decision"], "pending")
        self.assertEqual(self.commit.call_count, 1)
        d.editor.decide("rejected")
        d.primary.click()
        self.assertEqual(d.target, ("B", "1"))

    def test_postcommit_queue_still_contains_current_candidate(self):
        d = self.dialog
        self.commit.side_effect = None
        d.editor.decide("accepted")
        d.primary.click()
        self.commit.assert_called_once()
        self.assertEqual(d.target, ("A", "2"))
        self.assertIn("仍待确认", d.message.text())
        self.assertFalse(d.previous.isEnabled())

    def test_resume_mid_photo_checks_later_then_earlier_pending_before_switch(self):
        d = self.dialog
        rows = self.sources["A"]["stitch_alignment"]["candidates"]
        rows.append(dict(deepcopy(rows[0]), id="3"))
        d._load(("A", "2"))
        for decision, expected in (("accepted", ("A", "3")), ("rejected", ("A", "1")),
                                   ("accepted", ("B", "1"))):
            d.editor.decide(decision)
            d.primary.click()
            self.assertEqual(d.target, expected)
        self.assertEqual([row["decision"] for row in self.sources["A"]["stitch_alignment"]["candidates"]],
                         ["accepted", "accepted", "rejected"])

    def test_rechecks_group_after_commit_and_counts_dropdown_visits(self):
        d = self.dialog
        d.editor.choice.setCurrentText("1")
        self.sources["A"]["stitch_alignment"]["candidates"][0]["decision"] = "rejected"
        self.sources["B"]["stitch_alignment"]["candidates"][0]["decision"] = "rejected"
        d.previous.click()
        self.assertEqual(d.target, ("A", "2"))
        self.assertEqual(d.primary.text(), "应用并完成检查")
        d.editor.decide("accepted")
        persist = self.commit.side_effect

        def add_pending(key, rows):
            persist(key, rows)
            self.sources["B"]["stitch_alignment"]["candidates"][0]["decision"] = "pending"

        self.commit.side_effect = add_pending
        d.primary.click()
        self.assertTrue(d.isVisible())
        self.assertEqual(d.target, ("B", "1"))


class PreviewBeforeConfirmTests(unittest.TestCase):
    """A hand-added candidate is shown in the composite before it can be applied (R11)."""

    setUpClass = ContinuousReviewTests.__dict__["setUpClass"]

    def setUp(self):
        ContinuousReviewTests.setUp(self)
        self.dialog.done(0)
        self.sources = {"A": self.sources["A"]}
        self.sources["A"]["stitch_alignment"]["candidates"][1]["id"] = "manual:0"
        self.renders = []

        def preview(source_id, rows, candidate_id, cancelled):
            self.renders.append((source_id, candidate_id, [row.get("decision") for row in rows]))
            if self.broken:
                raise ValueError("天空遮罩尚未就绪")
            return np.full((20, 30, 4), 200, np.uint8), False

        self.broken = False
        self.warmed = []
        backend = SimpleNamespace(project=SimpleNamespace(
            read_preview=lambda _: (np.zeros((64, 64, 3), np.uint8), (64, 64)), display_rgb=lambda image: image))
        state = lambda: ([("A", r["id"]) for r in self.sources["A"]["stitch_alignment"]["candidates"]
                          if r.get("decision", "pending") == "pending"], [], [], [], 0)
        self.dialog = StitchReviewDialog(None, backend, "", ("A", "manual:0"), self.sources.__getitem__,
                                         self.commit, state, preview, self.warmed.append)
        self.addCleanup(self.dialog.close)

    def finish(self):
        job = self.dialog._photo.preview._job
        self.assertTrue(job.wait(5000))
        self.app.processEvents()

    def test_keeping_a_hand_added_candidate_shows_its_composite(self):
        d = self.dialog
        photo = d._photo
        d.editor.decide("accepted")
        self.assertIs(photo.tabs.currentWidget(), photo.preview)
        self.finish()
        self.assertEqual(self.renders, [("A", "manual:0", [None, "accepted"])])
        self.assertIsNotNone(photo.preview.view._pixmap)
        d.primary.click()
        self.assertEqual(self.commit.call_count, 1)

    def test_applying_waits_for_a_preview_of_the_current_outline(self):
        d = self.dialog
        d.editor.decide("accepted")
        self.finish()
        d._photo.tabs.setCurrentIndex(0)
        d.editor.handles[0].setPos(d.editor.handles[0].x() + 1, d.editor.handles[0].y())
        d.editor.rows[1]["decision"] = "accepted"  # moving a vertex resets the decision; keep it again
        d.primary.click()
        self.commit.assert_not_called()
        self.assertIn("先查看合成预览", d.message.text())
        self.finish()
        self.assertEqual(len(self.renders), 2)
        d.primary.click()
        self.assertEqual(self.commit.call_count, 1)

    def test_a_preview_that_cannot_render_says_why_and_does_not_block(self):
        d = self.dialog
        self.broken = True
        d.editor.decide("accepted")
        self.finish()
        self.assertIn("天空遮罩", d._photo.preview.status.text())
        d.primary.click()
        self.assertEqual(self.commit.call_count, 1)

    def test_a_hand_added_candidate_warms_the_preview_up_once(self):
        self.assertTrue(self.dialog._warming.wait(5000))
        self.assertEqual(len(self.warmed), 1)

    def test_other_candidates_need_no_preview_but_can_open_one(self):
        d = self.dialog
        d.editor.choice.setCurrentIndex(0)
        d.editor.decide("accepted")
        self.assertEqual(self.renders, [])
        d._photo.tabs.setCurrentWidget(d._photo.preview)
        self.finish()
        d.editor.choice.setCurrentIndex(1)  # follows the chosen candidate while open
        self.finish()
        self.assertEqual([row[1] for row in self.renders], ["1", "manual:0"])
        d._photo.tabs.setCurrentIndex(0)
        d.editor.decide("rejected")
        d.editor.decisions()
        d.editor.rows[0]["decision"] = "rejected"  # another trail of the photo changed: render again
        d._photo.tabs.setCurrentWidget(d._photo.preview)
        self.finish()
        self.assertEqual(len(self.renders), 3)
