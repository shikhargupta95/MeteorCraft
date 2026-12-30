"""Emptied raw developments are rebuilt before the job that reads them, on tiny generated DNGs."""
import json
import os
import threading
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import rawpy
import tifffile
from PyQt5 import QtWidgets

from meteor_align import raw_frames, raw_input
from meteorcraft_ui import raw_restore, stitching
from meteorcraft_ui.app import ProjectController
from meteorcraft_ui.application import raw_restore as raw_jobs, reference_actions
from meteorcraft_ui.application.session import ProjectSession
from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui.theme import apply_theme
from meteorcraft_ui.ui.window import MainWindow
from meteorcraft_ui.application.raw_restore import kept, processing_rows, releasable_rows
from tests.backend.test_raw_input import tiny_dng


@unittest.skipUnless(os.name == "nt", "sparse files are released through Windows")
class RawRestoreTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        patcher = patch.object(raw_input, "_converter", return_value=None)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.raw = tiny_dng(root / "frame.dng")
        self.path = raw_input.develop([self.raw], root / "out")[0]["path"]
        self.full = Path(self.path).read_bytes()
        self.rows = [dict(id="M1", path=self.path, original_path=str(self.raw))]
        self.errors, self.relinks = [], []
        window = QtWidgets.QWidget()
        window.show_error = self.errors.append
        session = SimpleNamespace(relink_material=lambda *args, **kwargs: self.relinks.append((args, kwargs)))
        self.controller = SimpleNamespace(window=window, busy=False, session=session, _refresh=lambda: None)

    def test_hollow_photos_are_rebuilt_and_others_cost_nothing(self):
        with patch.object(raw_restore, "ProcessingThread", side_effect=AssertionError):
            self.assertTrue(raw_restore.ensure(self.controller, [dict(id="T", path=self.path)]))
        raw_frames.hollow(self.path)
        self.assertTrue(raw_restore.ensure(self.controller, self.rows))
        self.assertEqual((Path(self.path).read_bytes(), self.errors, self.controller.busy), (self.full, [], False))

    def test_a_second_restore_is_refused_while_one_is_waiting(self):
        raw_frames.hollow(self.path)
        self.controller.restoring = True
        self.assertFalse(raw_restore.ensure(self.controller, self.rows))
        self.assertTrue(raw_frames.is_hollow(self.path))

    def test_a_missing_raw_or_a_full_drive_stops_the_job(self):
        raw_frames.hollow(self.path)
        with patch.object(raw_restore.raw_workspace, "free_bytes", return_value=0):
            self.assertFalse(raw_restore.ensure(self.controller, self.rows))
        self.raw.unlink()
        self.assertFalse(raw_restore.ensure(self.controller, self.rows))
        self.assertIn("frame.dng", self.errors[-1])
        self.assertEqual(len(self.errors), 2)
        self.assertTrue(raw_frames.is_hollow(self.path))

    def test_a_different_picture_is_published_only_after_the_user_agrees(self):
        raw_frames.hollow(self.path)
        with tifffile.TiffFile(self.path, mode="r+") as image:
            tag = image.pages[0].tags[270]
            tag.overwrite(json.dumps(dict(json.loads(tag.value), pixels="0" * 40)))
        for answer, published in ((QtWidgets.QMessageBox.Cancel, False), (QtWidgets.QMessageBox.Yes, True)):
            with patch.object(QtWidgets.QMessageBox, "question", return_value=answer):
                self.assertFalse(raw_restore.ensure(self.controller, self.rows))  # never carry on into the job
            self.assertEqual(not raw_frames.is_hollow(self.path), published)
            self.assertEqual(os.listdir(Path(self.path).parent), [Path(self.path).name])
        self.assertEqual(self.relinks, [(("M1", self.path), dict(regenerated=True))])

    def test_only_aligned_meteor_frames_with_everything_rejected_may_be_emptied(self):
        def row(name, **changes):
            return {**dict(id=name, usage="meteor", path=f"C:/w/{name}.tif", original_path=f"C:/r/{name}.NEF",
                           calibration=dict(mode="stitch_spherical"),
                           stitch_alignment=dict(candidates=[dict(decision="rejected")])), **changes}

        sources = [
            row("rejected"), row("none", stitch_alignment=dict(candidates=[])),
            row("accepted", stitch_alignment=dict(candidates=[dict(decision="accepted")])),
            row("pending", stitch_alignment=dict(candidates=[dict(decision="pending")])),
            row("undecided", stitch_alignment=dict(candidates=[{}])),
            row("outlined", polygons=[[0, 0]]), row("unaligned", calibration={}),
            row("unchecked", stitch_alignment={}), row("relinked", relinked_review=dict(candidates=[])),
            row("migrate", stitch_migration_error="x"), row("base", usage="base"), row("both", usage="both"),
            row("ha", usage="ha"), row("tiff", original_path=""), row("reference"), row("chosen"),
        ]
        project = dict(sources=sources, reference="C:/w/reference.tif", meteorcraft_ui=dict(
            selected_reference=dict(flavor="external", image="C:/w/chosen.tif")))
        with patch.object(raw_jobs, "spherical_reference", return_value=True):
            self.assertEqual([item["id"] for item in releasable_rows(project)], ["rejected", "none"])
            project["meteorcraft_ui"]["selected_reference"]["flavor"] = "camera"
            self.assertEqual(releasable_rows(project), [])
        with patch.object(raw_jobs, "spherical_reference", return_value=False):
            self.assertEqual(releasable_rows(project), [])

    def test_free_space_empties_only_after_confirming_and_never_beside_a_task(self):
        self.controller.recovery = SimpleNamespace(capturing=False)
        self.controller.session = SimpleNamespace(path="p", project={})
        plan = [dict(path=self.path, raw=str(self.raw), bytes=1)]
        box = QtWidgets.QMessageBox
        with patch.object(raw_restore, "free_plan", return_value=plan), patch.object(box, "information"), \
                patch.object(raw_restore.ConfirmFreeSpaceDialog, "exec_") as answer:
            self.controller.busy = True
            raw_restore.free_space(self.controller)
            self.controller.busy, self.controller.recovery.capturing = False, True
            raw_restore.free_space(self.controller)
            self.controller.recovery.capturing = False
            answer.return_value = QtWidgets.QDialog.Rejected
            raw_restore.free_space(self.controller)
            self.assertFalse(raw_frames.is_hollow(self.path))
            answer.return_value = QtWidgets.QDialog.Accepted
            raw_restore.free_space(self.controller)
        self.assertTrue(raw_frames.is_hollow(self.path))
        self.assertEqual(answer.call_count, 2)

    def test_showing_an_emptied_photo_uses_the_raw_and_develops_nothing(self):
        raw_frames.hollow(self.path)
        session = ProjectSession.__new__(ProjectSession)
        session._mutex = threading.RLock()
        session._active = SimpleNamespace(loaded=dict(sources=self.rows))
        thumb = SimpleNamespace(format=rawpy.ThumbFormat.BITMAP, data=np.full((40, 60, 3), 7, np.uint8))

        class Camera:  # the generated DNG carries no embedded preview
            sizes = SimpleNamespace(flip=6)

            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def extract_thumb(self):
                return thumb

        with patch.object(rawpy, "imread", return_value=Camera()), \
                patch.object(raw_input, "develop", side_effect=AssertionError):
            pixels = session.read_material_preview(self.path)
        self.assertEqual((pixels.shape, int(pixels.max())), ((60, 40, 3), 7))
        with self.assertRaisesRegex(ValueError, "frame.dng"):
            raw_frames.preview(self.raw)
        self.assertTrue(raw_frames.is_hollow(self.path))

    def test_each_task_asks_for_the_photos_it_reads(self):
        sources = [dict(id="outline", usage="meteor", polygons=[[0, 0]]),
                   dict(id="accepted", usage="meteor", stitch_alignment=dict(candidates=[dict(decision="accepted")])),
                   dict(id="empty", usage="meteor", stitch_alignment=dict(candidates=[dict(decision="rejected")])),
                   dict(id="base", usage="base")]
        session = SimpleNamespace(project=dict(sources=sources), _backend=SimpleNamespace(
            enabled=lambda row, purpose: row["usage"] == purpose))

        def ids(*args, **kwargs):
            return [row["id"] for row in processing_rows(session, *args, **kwargs)]

        meteors = ["outline", "accepted", "empty"]
        self.assertEqual(ids("meteor_detect", "meteor"), meteors)
        self.assertEqual(ids("solve", "meteor"), meteors)
        self.assertEqual(ids("classify", "meteor", source_ids=["empty"]), ["empty"])
        self.assertEqual(ids("solve", "base"), ["base"])
        self.assertEqual(ids("settings", "meteor"), [])
        for kind in ("meteor_adopt", "export_inspect", "export_preview", "export_run", "meteor_preview"):
            self.assertEqual(ids(kind, "meteor"), ["outline", "accepted"], kind)
        self.assertEqual(ids("meteor_preview", "meteor", dict(view="source", source_id="empty")), ["empty"])
        self.assertEqual([row["id"] for row in kept(session.project)], ["outline", "accepted"])


@unittest.skipUnless(os.name == "nt", "sparse files are released through Windows")
class EmptiedPhotoInAProjectTest(unittest.TestCase):
    """The real controller and session: what an emptied photo may be, and may not become."""

    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        prepare_qt()
        apply_theme(cls.app, "dark")

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name).resolve()
        for patcher in (patch.dict(os.environ, {"METEOR_CONFIG_HOME": str(root / "config"),
                                                "METEOR_CACHE_ROOT": str(root / "cache")}),
                        patch.object(raw_input, "_converter", return_value=None)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.raw = tiny_dng(root / "frame.dng")
        self.path = raw_input.develop([self.raw], root / "out")[0]["path"]
        self.full = Path(self.path).read_bytes()
        self.session = ProjectSession(Path(__file__).resolve().parents[2])
        self.addCleanup(self.session.close)
        self.window = MainWindow()
        self.addCleanup(self.window.close)
        self.errors = []
        self.window.show_error = lambda text: text and self.errors.append(text)
        self.controller = ProjectController(self.session, self.window)
        self.controller.recovery._timer.stop()
        self.session.create("raw", root)

    def add(self, purpose):
        result = self.session.scan_materials([self.path])
        result["items"][0]["original_path"] = str(self.raw)
        self.session.apply_material_import(result, purpose, self.session.material_token)

    def settle(self, condition=lambda: False, seconds=20):
        end = time.time() + seconds
        quiet = 0
        while quiet < 30 and time.time() < end:
            self.app.processEvents()
            time.sleep(.01)
            quiet = 0 if self.controller.busy else quiet + 1
            if condition():
                break

    def test_a_photo_that_is_more_than_a_meteor_frame_is_rebuilt_when_shown(self):
        self.add("meteor")
        raw_frames.hollow(self.path)
        self.controller._refresh()
        self.settle(seconds=2)
        self.assertTrue(raw_frames.is_hollow(self.path))  # an emptied meteor frame stays emptied
        # As after undo, or when another project emptied a photo this one uses as its base.
        self.session.set_material_usage(self.session.project["sources"][0]["id"], "base")
        self.controller._refresh()
        self.settle(lambda: not raw_frames.is_hollow(self.path))
        self.assertEqual(Path(self.path).read_bytes(), self.full)

    def test_a_missing_raw_is_reported_once(self):
        self.add("base")
        raw_frames.hollow(self.path)
        self.raw.unlink()
        for _ in range(3):
            self.controller._refresh()
            self.settle(seconds=2)
        self.assertEqual(len(self.errors), 1, self.errors)
        self.assertIn("frame.dng", self.errors[0])

    def test_an_emptied_file_cannot_be_imported_or_adopted_by_its_path(self):
        raw_frames.hollow(self.path)
        self.controller.import_materials([self.path], "base")
        self.settle(seconds=5)
        self.assertEqual(self.session.project["sources"], [])
        with self.assertRaisesRegex(ValueError, "RAW"):
            reference_actions.inspect_image(self.session, self.path)

    def test_stitching_rebuilds_a_base_photo_emptied_behind_its_back(self):
        second = tiny_dng(self.raw.with_name("second.dng"), value=6000)
        other = raw_input.develop([second], Path(self.path).parent)[0]["path"]
        self.add("base")
        result = self.session.scan_materials([other])
        result["items"][0]["original_path"] = str(second)
        self.session.apply_material_import(result, "base", self.session.material_token)
        self.session.set_panorama_mode("local")
        self.controller._refresh()
        self.settle(seconds=3)
        for start in (self.controller.stitching.start, lambda: self.controller.stitching.start_export("x", {})):
            raw_frames.hollow(self.path)  # as a second window of the app would, without this one noticing
            with patch.object(stitching, "StitchWorker"), patch.object(stitching, "StitchExportWorker"), \
                    patch.object(self.controller.stitching, "composition", b"saved"), \
                    patch.object(self.controller.stitching, "refresh"), \
                    patch.object(stitching, "_signature", return_value=self.controller.stitching.geometry_key[1]):
                start()
            self.assertFalse(raw_frames.is_hollow(self.path))
            self.controller.busy, self.controller.stitching.worker = False, None
            if self.controller.tasks.running:
                self.controller.tasks.finish({"state": "cancelled", "message": ""})


if __name__ == "__main__":
    unittest.main()
