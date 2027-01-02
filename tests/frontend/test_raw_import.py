"""Camera raws become developed TIFFs on import; the develop engine is mocked."""

import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import patch
from zipfile import ZipFile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PIL import ImageCms
from PyQt5 import QtCore, QtGui, QtWidgets
import tifffile

from meteor_align import final_export, raw_input, raw_workspace
from meteorcraft_ui.app import ProjectController
from meteorcraft_ui.application import recovery
from meteorcraft_ui.application.reference_actions import inspect_image
from meteorcraft_ui.application.session import ProjectError, ProjectSession
from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui import materials, working_folder
from meteorcraft_ui.ui.theme import apply_theme
from meteorcraft_ui.ui.window import MainWindow
from tests.tempcache import cache_root

ROOT = Path(__file__).resolve().parents[2]
ICC = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()


class FakeDeveloper:
    """Stands in for meteor_align.raw_input: a raw "develops" into a tiny TIFF named after it."""

    def __init__(self, test, folder, size=(48, 72)):
        self.folder, self.size, self.developed, self.writes = folder, size, [], 0
        folder.mkdir(exist_ok=True)
        for name in ("raw_info", "estimated_bytes", "developed_path", "is_current", "develop", "is_developed",
                     "made_from", "is_jpeg_frame"):
            patcher = patch.object(raw_input, name, getattr(self, name))
            patcher.start()
            test.addCleanup(patcher.stop)

    def raw_info(self, path):
        if "bad" in Path(path).stem:
            raise ValueError("unsupported camera")
        return dict(width=self.size[1], height=self.size[0], bit_depth=16)

    def estimated_bytes(self, info, encoding="tiff16"):
        return info["width"] * info["height"] * (6 if encoding == "tiff16" else 3)

    def developed_path(self, raw, folder, encoding="tiff16"):
        digest = hashlib.sha256(str(Path(raw).resolve()).encode("utf-8")).hexdigest()[:8]
        return Path(folder) / f"{Path(raw).stem}_{digest}{'' if encoding == 'tiff16' else '-jpeg'}.tif"

    def _current(self, raw, folder, encoding):
        for kind in dict.fromkeys((encoding, "tiff16")):
            path = self.developed_path(raw, folder, kind)
            if path.is_file():
                return path
        return None

    def is_current(self, raw, folder, encoding="tiff16"):
        return self._current(raw, folder, encoding) is not None

    def made_from(self, target, raw):
        return Path(target).is_file() and Path(target).name.startswith(self.developed_path(raw, self.folder).stem)

    def is_jpeg_frame(self, path):
        return Path(path).stem.endswith("-jpeg") and Path(path).is_file()

    def is_developed(self, path):
        return Path(path).parent == self.folder

    def develop(self, raws, folder, progress=None, cancelled=None, encoding="tiff16"):
        rows = []
        for index, raw in enumerate(raws, 1):
            if cancelled and cancelled():
                break
            path = self._current(raw, folder, encoding)
            if path is None:
                path = self.developed_path(raw, folder, encoding)
                self.writes += 1
                if encoding == "tiff16":
                    tifffile.imwrite(path, np.full((*self.size, 3), 100 + self.writes, np.uint16),
                                     photometric="rgb", iccprofile=ICC)
                else:
                    tifffile.imwrite(path, np.full((*self.size, 3), 100, np.uint8), photometric="rgb",
                                     compression="jpeg", compressionargs=dict(outcolorspace="rgb"), iccprofile=ICC)
            self.developed.append(str(raw))
            rows.append(dict(raw=str(raw), path=str(path)))
            if progress:
                progress(index, len(raws), Path(raw).name)
        return rows


class JpegImportTest(unittest.TestCase):
    """The real converter and session: a JPG is accepted for every purpose."""

    def test_base_meteor_and_ha_imports_keep_the_jpg_as_original(self):
        from PIL import Image
        from meteorcraft_ui.application.material_tasks import MaterialScanThread

        temp = TemporaryDirectory(prefix="jpg-", dir=cache_root())
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name).resolve()
        isolation = patch.dict(os.environ, {"METEOR_CONFIG_HOME": str(folder / "config"),
                                            "METEOR_CACHE_ROOT": str(folder / "cache")})
        isolation.start()
        self.addCleanup(isolation.stop)
        session = ProjectSession(ROOT)
        self.addCleanup(session.close)
        session.create("jpg", folder)
        for level, purpose in enumerate(("base", "meteor", "ha")):
            photo = folder / f"{purpose}.jpg"
            Image.new("RGB", (72, 48), (40 * level + 20,) * 3).save(photo)
            worker = MaterialScanThread(session, [str(photo)], purpose, session.material_token,
                                        folder=folder / "made")
            worker.space_requested.connect(lambda *_: worker.space_answered.set(), QtCore.Qt.DirectConnection)
            worker.run()
            self.assertEqual((worker.error, worker.result["issues"]), ("", []))
            session.apply_material_import(worker.result, purpose, session.material_token)
            source = session.project["sources"][-1]
            self.assertEqual(source["original_path"], str(photo))
            self.assertEqual(Path(source["path"]).parent, folder / "made")
            self.assertEqual(session.read_material_preview(source["path"]).shape, (48, 72, 3))
        self.assertEqual(len(session.project["sources"]), 3)


class RawSessionTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(prefix="raw-", dir=cache_root())
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name).resolve()
        isolation = patch.dict(os.environ, {"METEOR_CONFIG_HOME": str(self.folder / "config"),
                                            "METEOR_CACHE_ROOT": str(self.folder / "cache")})
        isolation.start()
        self.addCleanup(isolation.stop)
        self.fake = FakeDeveloper(self, self.folder / "developed")
        self.session = ProjectSession(ROOT)
        self.addCleanup(self.session.close)
        self.session.create("raw", self.folder)

    def raw(self, name="IMG_1.NEF"):
        path = self.folder / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"camera raw")
        return path

    def scan(self, raw):
        tiff = self.fake.develop([raw], self.fake.folder)[0]["path"]
        result = self.session.scan_materials([tiff])
        result["items"][0]["original_path"] = str(raw)
        return result

    def add(self, raw, purpose="meteor"):
        return self.session.apply_material_import(self.scan(raw), purpose, self.session.material_token)

    def source(self):
        return self.session.project["sources"][0]

    def test_import_stores_the_raw_and_it_survives_save_as_reopen_and_undo(self):
        raw = self.raw()
        self.add(raw)
        self.assertEqual(self.source()["original_path"], str(raw))
        self.assertIn("IMG_1", Path(self.source()["path"]).name)
        self.assertTrue(self.session.history_step())
        self.assertEqual(self.session.project["sources"], [])
        self.assertTrue(self.session.history_step(redo=True))
        self.session.save()
        path = self.session.path
        self.session.save_as(self.folder / "copy.mcproj")
        for project in (path, self.folder / "copy.mcproj"):
            self.session.open(project)
            self.assertEqual(self.source()["original_path"], str(raw))
        with ZipFile(self.session.path) as package:
            self.assertFalse([name for name in package.namelist() if "IMG_1" in name])

    def test_the_same_raw_is_imported_once(self):
        raw = self.raw()
        self.add(raw)
        self.assertEqual(self.add(raw)["duplicates"], 1)
        self.fake.folder = self.folder / "other"
        self.fake.folder.mkdir()
        self.assertEqual(self.add(raw)["duplicates"], 1)
        self.assertEqual(self.add(raw, "base")["shared"], 1)
        self.assertEqual(len(self.session.project["sources"]), 1)

    def test_recovery_needs_the_tiff_but_not_the_raw(self):
        raw = self.raw()
        self.add(raw)
        document = dict(sources=[dict(self.source())])
        raw.unlink()
        self.assertEqual(recovery._missing_sources(document, self.folder), "")
        Path(document["sources"][0]["path"]).unlink()
        self.assertNotEqual(recovery._missing_sources(document, self.folder), "")

    def test_export_reads_the_developed_tiff(self):
        raw = self.raw()
        self.add(raw)
        item = dict(self.source())
        self.assertEqual(final_export.original_file(item), item["path"])
        self.assertEqual(final_export.original_size(item), [72, 48])
        raw.unlink()
        with patch.object(raw_input, "is_developed", return_value=False):
            self.assertEqual(final_export.original_file(item), item["path"])

    def test_a_deleted_tiff_is_developed_again_in_place(self):
        raw = self.raw()
        self.add(raw, "meteor")
        source = self.source()
        tiff = source["path"]
        self.assertFalse(self.session.relink_material(source["id"], tiff, original_path=str(raw)))
        Path(tiff).unlink()
        self.fake.develop([raw], self.fake.folder)
        self.assertTrue(self.session.relink_material(source["id"], tiff, original_path=str(raw), regenerated=True))
        self.assertEqual((self.source()["path"], self.source()["original_path"]), (tiff, str(raw)))
        self.assertIn("status", self.source())

    def test_a_tiff_developed_again_at_another_size_is_refused(self):
        raw = self.raw()
        self.add(raw)
        source = self.source()
        Path(source["path"]).unlink()
        self.fake.size = (48, 70)
        self.fake.develop([raw], self.fake.folder)
        with self.assertRaises(ProjectError):
            self.session.relink_material(source["id"], source["path"], original_path=str(raw), regenerated=True)
        self.assertEqual(self.source(), source)

    def test_relink_follows_a_moved_raw_and_forgets_it_for_a_foreign_tiff(self):
        raw = self.raw()
        self.add(raw)
        source_id = self.source()["id"]
        moved = raw.rename(self.folder / "IMG_2.NEF")
        tiff = self.fake.develop([moved], self.fake.folder)[0]["path"]
        self.assertTrue(self.session.relink_material(source_id, tiff, original_path=str(moved)))
        self.assertEqual(self.source()["original_path"], str(moved))
        foreign = self.folder / "edited.tif"
        tifffile.imwrite(foreign, np.zeros((48, 72, 3), np.uint16), photometric="rgb")
        self.assertTrue(self.session.relink_material(source_id, foreign))
        self.assertNotIn("original_path", self.source())

    def test_relink_refuses_a_raw_already_in_the_project(self):
        first, second = self.raw("A.NEF"), self.raw("B.NEF")
        self.add(first)
        self.add(second)
        source_id = self.session.project["sources"][1]["id"]
        tiff = self.folder / "other.tif"
        tifffile.imwrite(tiff, np.zeros((48, 72, 3), np.uint16), photometric="rgb")
        with self.assertRaises(ProjectError):
            self.session.relink_material(source_id, tiff, original_path=str(first))

    def test_regenerated_ha_tiff_is_registered_again(self):
        raw = self.raw()
        self.add(raw, "ha")
        source = self.source()
        tiff = Path(source["path"])
        layer = self.session.project["meteorcraft_ui"]["ha"]["layers"][0]
        tiff.unlink()
        self.fake.develop([raw], self.fake.folder)
        os.utime(tiff, ns=(1, 1))
        self.assertTrue(self.session.relink_material(source["id"], tiff, original_path=str(raw), regenerated=True))
        renewed = self.session.project["meteorcraft_ui"]["ha"]["layers"][0]
        self.assertNotEqual(renewed["signature"], layer["signature"])
        self.assertEqual(renewed["status"], "pending")


class RawControllerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        apply_theme(cls.app)

    def setUp(self):
        temp = TemporaryDirectory(prefix="raw-gui-", dir=cache_root())
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name).resolve()
        isolation = patch.dict(os.environ, {"METEOR_CONFIG_HOME": str(self.folder / "config"),
                                            "METEOR_CACHE_ROOT": str(self.folder / "cache")})
        isolation.start()
        self.addCleanup(isolation.stop)
        self.fake = FakeDeveloper(self, self.folder / "developed")
        self.photos = self.folder / "night"
        self.photos.mkdir()
        self.asked = []
        self.answers = dict(folder=self.fake.folder, space=True)
        for module, name, answer in (
                (working_folder, "ensure_working_folder", lambda window: self.answers["folder"]),
                (working_folder, "confirm_space", self.confirm_space),
                (raw_workspace, "working_folder", lambda: self.answers["folder"])):
            patcher = patch.object(module, name, answer)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.session = ProjectSession(ROOT)
        self.addCleanup(self.session.close)
        self.session.create("raw", self.folder)
        self.window = MainWindow()
        self.controller = ProjectController(self.session, self.window)
        self.controller._refresh()
        self.window.show()
        self.addCleanup(self.close_window)
        flow = patch.object(self.controller.processing.flow, "classify_import")
        flow.start()
        self.addCleanup(flow.stop)

    def close_window(self):
        self.controller.cancel_import()
        self.wait()
        self.controller._close_import_report()
        self.window.allow_close = True
        self.window.close()
        self.window.deleteLater()
        self.app.processEvents()

    def confirm_space(self, window, count, required, folder):
        self.asked.append((count, required, folder, len(self.fake.developed)))
        return self.answers["space"]

    def wait(self):
        deadline = time.monotonic() + 15
        quiet = 0
        while quiet < 20 and time.monotonic() < deadline:
            self.app.processEvents()
            time.sleep(.005)
            busy = self.controller.busy or self.controller._preview_thread is not None
            quiet = 0 if busy else quiet + 1
        self.assertLess(time.monotonic(), deadline, "background task did not finish")

    def raw(self, name):
        path = self.photos / name
        path.write_bytes(b"camera raw")
        return str(path)

    def tiff(self, name):
        path = self.photos / name
        tifffile.imwrite(path, np.zeros((48, 72, 3), np.uint16), photometric="rgb", iccprofile=ICC)
        return str(path)

    def sources(self):
        return (self.session.project or {}).get("sources", [])

    def report(self):
        box = self.controller._import_report
        return "" if box is None else box.findChild(QtWidgets.QPlainTextEdit).toPlainText()

    def test_raws_are_developed_after_the_space_check(self):
        paths = [self.raw("A.NEF"), self.raw("bad.CR3"), self.tiff("C.tif")]
        self.assertTrue(self.controller.import_materials(paths, "meteor"))
        self.wait()
        self.assertEqual(self.asked, [(1, 48 * 72 * 6, self.fake.folder, 0)])
        self.assertEqual([row.get("original_path") for row in self.sources()], [paths[0], None])
        self.assertIn("bad.CR3", self.report())
        self.assertIn("unsupported camera", self.report())

    def test_a_folder_changed_in_the_space_dialog_is_estimated_and_confirmed_again(self):
        raws = [self.raw("A.NEF"), self.raw("B.NEF")]
        first, second = self.fake.folder, self.folder / "second"
        second.mkdir()
        self.fake.develop(raws[:1], first)  # only the old folder already holds A
        def choose_another(window, count, required, folder):
            self.confirm_space(window, count, required, folder)
            self.answers["folder"] = second
            return True
        with patch.object(working_folder, "confirm_space", choose_another):
            self.controller.import_materials(raws, "meteor")
            self.wait()
        self.assertEqual([(count, folder) for count, _, folder, _ in self.asked], [(1, first), (2, second)])
        self.assertEqual({Path(row["path"]).parent for row in self.sources()}, {second})

    def test_current_results_are_not_asked_about_again(self):
        raw = self.raw("A.NEF")
        self.fake.develop([raw], self.fake.folder)
        self.controller.import_materials([raw], "base")
        self.wait()
        self.assertEqual((self.asked, self.fake.writes, len(self.sources())), ([], 1, 1))

    def test_declining_the_folder_or_the_space_imports_nothing_quietly(self):
        raw = self.raw("A.NEF")
        self.answers["folder"] = None
        self.assertFalse(self.controller.import_materials([raw], "meteor"))
        self.answers.update(folder=self.fake.folder, space=False)
        self.controller.start_sequence([raw])
        self.wait()
        self.assertEqual((self.sources(), self.fake.developed, self.report()), ([], [], ""))
        self.assertFalse(self.window._banner.isVisible())

    def test_cancel_while_developing_keeps_results_and_imports_nothing(self):
        raws = [self.raw("A.NEF"), self.raw("B.NEF")]
        def develop(batch, folder, *args, **kwargs):
            rows = self.fake.develop(batch[:1], folder)
            self.controller._import_thread.cancelled.set()
            return rows
        with patch.object(raw_input, "develop", develop):
            self.controller.import_materials(raws, "meteor")
            self.wait()
        self.assertEqual(self.sources(), [])
        self.assertEqual(len(list(self.fake.folder.iterdir())), 1)

    def test_an_unreadable_earlier_result_fails_only_its_own_raw(self):
        raws = [self.raw("A.NEF"), self.raw("B.NEF")]
        def is_current(raw, folder, *args, **kwargs):
            if raw == raws[0]:
                raise OSError("locked")
            return False
        with patch.object(raw_input, "is_current", is_current):
            self.controller.import_materials(raws, "meteor")
            self.wait()
        self.assertEqual([row["original_path"] for row in self.sources()], raws[1:])
        self.assertIn("locked", self.report())

    def test_a_raw_that_can_no_longer_be_developed_keeps_its_earlier_result(self):
        raw = Path(self.raw("bad_1.NEF"))  # e.g. Adobe DNG Converter was removed since
        self.fake.develop([raw], self.fake.folder)
        self.controller.import_materials([str(raw)], "meteor")
        self.wait()
        self.assertEqual([Path(row["original_path"]).name for row in self.session.project["sources"]], [raw.name])

    def test_a_failed_development_is_an_import_issue(self):
        raw = self.raw("A.NEF")
        with patch.object(raw_input, "develop", lambda *args, **kwargs: [dict(raw=raw, error="decode failed")]):
            self.controller.import_materials([raw], "meteor")
            self.wait()
        self.assertEqual(self.sources(), [])
        self.assertIn("decode failed", self.report())

    def test_batches_without_raws_never_ask_for_a_folder(self):
        with patch.object(working_folder, "ensure_working_folder", side_effect=AssertionError):
            self.controller.import_materials([self.tiff("A.tif")], "meteor")
            self.wait()
        self.assertEqual(len(self.sources()), 1)
        self.assertNotIn("original_path", self.sources()[0])

    def use_jpeg(self):
        raw_workspace.set_meteor_encoding("jpeg")

    def names(self):
        return [Path(row["path"]).name.endswith("-jpeg.tif") for row in self.sources()]

    def test_only_meteor_imports_use_the_jpeg_choice(self):
        self.use_jpeg()
        self.controller.import_materials([self.raw("A.NEF")], "meteor")
        self.wait()
        self.controller.import_materials([self.raw("B.NEF")], "base")
        self.wait()
        self.controller.import_materials([self.raw("H.ARW")], "ha")
        self.wait()
        self.assertEqual(self.names(), [True, False, False])
        self.assertEqual([required for _, required, *_ in self.asked], [48 * 72 * 3, 48 * 72 * 6, 48 * 72 * 6])

    def test_reimport_after_the_setting_changed_adds_nothing_and_keeps_the_alignment(self):
        raws = [self.raw("A.NEF"), self.raw("B.NEF")]
        self.controller.import_materials(raws[:1], "meteor")
        self.wait()
        self.use_jpeg()
        self.controller.import_materials(raws[1:], "meteor")
        self.wait()
        before = [dict(row) for row in self.sources()]
        for encoding in ("jpeg", "tiff16"):
            raw_workspace.set_meteor_encoding(encoding)
            self.controller.import_materials(raws, "meteor")
            self.wait()
        self.assertEqual(self.sources(), before)
        self.assertEqual(self.fake.writes, 2)
        self.assertEqual(self.names(), [False, True])

    def test_a_jpeg_meteor_imported_as_base_moves_to_the_tiff16(self):
        self.use_jpeg()
        raw = self.raw("A.NEF")
        self.controller.import_materials([raw], "meteor")
        self.wait()
        self.controller.import_materials([raw], "base")
        self.wait()
        self.assertEqual([(row["usage"], row["original_path"]) for row in self.sources()], [("both", raw)])
        self.assertEqual(self.names(), [False])

    def test_switching_a_jpeg_meteor_to_the_base_develops_the_tiff16_or_changes_nothing(self):
        self.use_jpeg()
        raw = self.raw("A.NEF")
        self.controller.import_materials([raw], "meteor")
        self.wait()
        source = dict(self.sources()[0])
        with self.assertRaisesRegex(ProjectError, "JPEG"):
            self.session.set_material_usage(source["id"], "base")  # never, whatever the route
        os.rename(raw, raw + ".away")
        self.controller.set_material_usage(source["id"], "base")
        self.wait()
        self.assertEqual(self.sources(), [source])
        self.assertIn("A_", self.window._banner_text.text())
        os.rename(raw + ".away", raw)
        self.controller.set_material_usage(source["id"], "base")
        self.wait()
        self.assertEqual([(row["id"], row["usage"]) for row in self.sources()], [(source["id"], "base")])
        self.assertEqual(self.names(), [False])
        self.assertTrue(Path(self.sources()[0]["path"]).is_file())

    def test_a_jpeg_frame_is_developed_as_tiff16_before_it_is_adopted(self):
        self.use_jpeg()
        raws = [self.raw(name) for name in ("A.NEF", "B.NEF", "C.NEF")]
        actions = self.controller.reference_actions
        adopted = []
        real = actions.adopt_path

        def adopt(path):  # the sequence's middle frame, then what "use as base" runs
            adopted.append(path)
            if len(adopted) == 1:
                real(path)

        with patch.object(actions, "adopt_path", adopt), patch.object(actions, "_start") as start:
            self.controller.start_sequence(raws)
            self.wait()
        start.assert_not_called()
        self.assertEqual(adopted, [str(self.fake.developed_path(raws[1], self.fake.folder, "jpeg")),
                                   str(self.fake.developed_path(raws[1], self.fake.folder))])
        self.assertEqual(self.names(), [True, True, True])  # the meteor rows are untouched
        with self.assertRaisesRegex(ValueError, "JPEG"):
            inspect_image(self.session, self.sources()[0]["path"])

    def test_sequence_of_raws_takes_the_middle_frame_as_base(self):
        raws = [self.raw(name) for name in ("A.NEF", "B.NEF", "C.NEF")]
        with patch.object(self.controller.reference_actions, "adopt_path") as adopt:
            self.controller.start_sequence(raws)
            self.wait()
        adopt.assert_called_once_with(str(self.fake.developed_path(raws[1], self.fake.folder)))

    def test_folders_and_drops_prefer_the_tiff_but_chosen_files_are_taken(self):
        files = [self.raw("A.NEF"), self.tiff("a.tif")]
        self.assertEqual(materials._collect_dropped_tiffs([self.photos]), sorted(files, key=str.lower))
        for start in (lambda: self.window.import_material_files_requested.emit(files, "meteor"),
                      lambda: self.controller.start_sequence(files)):
            with patch.object(self.controller.reference_actions, "adopt_path"):
                start()
                self.wait()
            self.assertEqual([Path(row["path"]).name for row in self.sources()], ["a.tif"])
            self.assertIn("A.NEF", self.report())
        self.assertEqual(self.fake.developed, [])
        self.controller.import_materials(files, "meteor")
        self.wait()
        self.assertEqual(len(self.sources()), 2)

    def test_dropping_a_raw_with_its_tiff_on_the_base_page_adopts_the_tiff(self):
        files = [self.raw("A.NEF"), self.tiff("A.tif")]
        self.window._current_page = "panorama"
        mime = QtCore.QMimeData()
        mime.setUrls([QtCore.QUrl.fromLocalFile(path) for path in files])
        event = QtGui.QDropEvent(QtCore.QPointF(), QtCore.Qt.CopyAction, mime,
                                 QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)
        with patch.object(self.controller.reference_actions, "adopt_path") as adopt:
            self.window.dropEvent(event)
        adopt.assert_called_once_with(files[1])
        self.assertIn("A.NEF", self.report())

    def test_a_raw_base_is_developed_then_adopted_without_becoming_material(self):
        raw = self.raw("base.DNG")
        actions = self.controller.reference_actions
        with patch.object(QtWidgets.QFileDialog, "getOpenFileName", return_value=(raw, "")), \
                patch.object(actions, "_start") as start:
            actions.choose_reference()
            self.wait()
        self.assertEqual(self.sources(), [])
        self.assertEqual(start.call_count, 1)
        self.assertEqual(self.fake.developed, [raw])
        with patch.object(actions, "adopt_path") as adopt:
            actions.drop_base([raw, self.tiff("base.tif")])
        adopt.assert_called_once_with(str(self.photos / "base.tif"))

    def test_hydrogen_alpha_page_and_file_dialogs_accept_raws(self):
        raw = self.raw("ha.ARW")
        with patch.object(QtWidgets.QFileDialog, "getOpenFileNames", return_value=([raw], "")) as dialog:
            self.window._ha._add_layers()
            self.wait()
        self.assertIn("*.arw", dialog.call_args.args[3])
        self.assertEqual([(row["usage"], row["original_path"]) for row in self.sources()], [("ha", raw)])
        layers = self.session.project["meteorcraft_ui"]["ha"]["layers"]
        self.assertEqual([layer["path"] for layer in layers], [self.sources()[0]["path"]])

    def test_relink_offers_the_raw_of_a_deleted_tiff_and_develops_it_again(self):
        raw = self.raw("A.NEF")
        self.controller.import_materials([raw], "meteor")
        self.wait()
        source = self.sources()[0]
        Path(source["path"]).unlink()
        with patch.object(QtWidgets.QFileDialog, "getOpenFileName", return_value=(raw, "")) as dialog, \
                patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.Yes):
            self.controller.relink_photo(source["id"])
            self.wait()
        self.assertEqual(dialog.call_args.args[2], raw)
        self.assertTrue(Path(self.sources()[0]["path"]).is_file())
        self.assertEqual(self.fake.writes, 2)
        self.assertFalse(self.window._banner.isVisible())


if __name__ == "__main__":
    unittest.main()
