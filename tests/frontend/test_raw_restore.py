"""Emptied raw developments are rebuilt before the job that reads them, on tiny generated DNGs."""
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import tifffile
from PyQt5 import QtWidgets

from meteor_align import raw_frames, raw_input
from meteorcraft_ui import raw_restore
from meteorcraft_ui.application.raw_restore import kept, processing_rows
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


if __name__ == "__main__":
    unittest.main()
