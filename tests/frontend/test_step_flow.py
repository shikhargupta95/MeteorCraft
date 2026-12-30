"""The step flow through the real window and controller: sequence and base + meteors modes."""
import os, tempfile, unittest
from unittest import mock
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import tifffile
from PyQt5 import QtCore, QtGui, QtTest, QtWidgets
from PyQt5.QtCore import QCoreApplication, QEvent
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication, QDialog, QFileDialog

from meteorcraft_ui.app import ProjectController
from meteorcraft_ui.application.session import ProjectSession
from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui.theme import apply_theme
from meteorcraft_ui.ui.window import MainWindow

ROOT = Path(__file__).resolve().parents[2]


class StepFlowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QApplication.instance() or QApplication([])
        apply_theme(cls.app)

    def setUp(self):
        folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        frames = self.folder / "frames"
        frames.mkdir()
        rng = np.random.default_rng(3)
        self.files = []
        for number in (5, 1, 3, 2, 4):
            path = frames / f"DSC_{number}.tif"
            tifffile.imwrite(path, rng.integers(0, 2000, (60, 90, 3), np.uint16), photometric="rgb")
            self.files.append(str(path))
        self.session = ProjectSession(ROOT)
        (self.folder / "project").mkdir()
        self.session.create("flow", self.folder / "project")
        self.window = MainWindow()
        self.controller = ProjectController(self.session, self.window)
        self.controller.recovery._timer.stop()
        self.controller.processing.flow.classify_import = lambda *_: None  # its review dialog is modal
        self.controller._refresh()
        self.addCleanup(self._close)

    def _close(self):
        self.wait()
        self.controller._close_window()  # as the app closes: stops the detail workers first
        self.window.deleteLater()
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)

    def wait(self):
        for _ in range(600):
            QTest.qWait(50)
            if not self.controller.busy and not self.controller.tasks.running:
                QTest.qWait(100)
                if not self.controller.busy:
                    return
        self.fail("the controller stayed busy")

    def wait_until(self, condition):
        for _ in range(600):
            QTest.qWait(50)
            if condition():
                return
        self.fail("timed out: " + self.window._banner_text.text())

    def delivered(self):
        """Exported TIFF names, Hα files reduced to their suffix (the prefix is the source photo's name)."""
        names = (p.name for p in Path(self.window._export.delivery_directory).glob("*.tif"))
        return sorted(n[n.index("Ha_"):] if "Ha_" in n else n for n in names)

    def metadata(self):
        return self.session.project["meteorcraft_ui"]

    def test_a_sequence_imports_every_frame_and_takes_the_middle_one_as_base(self):
        self.controller.start_sequence(self.files)
        self.wait()
        project = self.session.project
        self.assertEqual(self.metadata()["workflow"], "sequence")
        self.assertEqual(Path(project["reference"]).name, "DSC_3.tif")
        self.assertEqual(self.metadata()["selected_reference"]["flavor"], "external")
        self.assertEqual({row["usage"] for row in project["sources"]}, {"meteor"})
        self.assertEqual(len(project["sources"]), 5)
        self.assertEqual(self.window.current_page, "panorama")
        self.session.save()
        path = self.session.path
        self.session.close()
        self.session.open(path)
        self.assertEqual(self.metadata()["workflow"], "sequence")

    def test_base_and_meteors_remembers_the_mode_and_opens_the_base_step(self):
        self.window._start.base.click()
        self.assertEqual(self.metadata()["workflow"], "base_meteors")
        self.assertEqual(self.window.current_page, "panorama")

    def test_a_project_without_a_mode_is_shown_as_base_and_meteors(self):
        self.controller.import_materials(self.files[:2], "meteor")
        self.wait()
        self.assertNotIn("workflow", self.metadata())
        self.assertIn("2", self.window._start.status.text())

    def test_base_step_changes_the_base_and_exports_it(self):
        self.controller.start_sequence(self.files)
        self.wait()
        card = self.window._panorama.sequence
        self.assertEqual(card.frames.count(), 5)
        self.assertEqual(card.frames.currentText(), "DSC_3.tif")
        self.assertFalse(card.use.isEnabled())
        self.assertIn("拍摄时间", card.coverage.text())
        self.assertIsNone(card.candidate)
        card.frames.setCurrentIndex(0)
        self.wait_until(lambda: card.thumbnail.pixmap() is not None and not card.thumbnail.pixmap().isNull())
        card.use.click()
        self.wait()
        self.assertTrue(self.session.project["reference"].endswith("DSC_1.tif"))
        self.assertEqual(card.frames.currentText(), "DSC_1.tif")

        self.window._navigate("panorama")
        self.window._panorama.export_base.click()
        self.wait()
        self.assertEqual(self.window.current_page, "export")
        export = self.window._export
        with mock.patch.object(QFileDialog, "getExistingDirectory", return_value=str(self.folder)):
            export.choose_directory.click()
        self.wait_until(lambda: export.action.isEnabled() and not self.controller.busy)
        export.action.click()
        self.wait_until(lambda: bool(export.delivery_directory))
        self.assertEqual(self.delivered(), ["全景底图.tif"])

    def test_ha_step_exports_base_with_ha_over_an_uploaded_base(self):
        self.controller.start_sequence(self.files)
        self.wait()
        ha = self.folder / "halpha.tif"
        tifffile.imwrite(ha, np.random.default_rng(5).integers(0, 2000, (60, 90), np.uint16))
        self.assertTrue(self.controller.import_materials([str(ha)], "ha"))
        self.wait()
        self.window._navigate("ha")
        page = self.window._ha
        self.wait_until(lambda: not page.busy)
        self.assertFalse(page.export_base_ha.isEnabled())
        page.identity_button.click()
        page.prepare_button.click()
        self.wait_until(lambda: not page.busy and page.export_base_ha.isEnabled())
        page.export_base_ha.click()
        self.assertEqual(self.window.current_page, "export")
        export = self.window._export
        self.wait_until(lambda: not self.controller.busy and not self.controller.exports.pending
                        and bool(self.session.export_status.get("inspection")))
        self.assertTrue(export.ha_choices["ha_rgb"].isChecked())
        with mock.patch.object(QFileDialog, "getExistingDirectory", return_value=str(self.folder)):
            export.choose_directory.click()
        self.wait_until(lambda: export.action.isEnabled() and not self.controller.busy)
        export.action.click()
        self.wait_until(lambda: bool(export.delivery_directory))
        first = export.delivery_directory
        self.assertEqual(self.delivered(), ["Ha_合成.tif"])  # base and Hα composited into one

        self.window._navigate("ha")
        self.wait_until(lambda: page.export_aligned.isEnabled())
        page.export_aligned.click()
        self.wait_until(lambda: export.ha_choices["ha_aligned"].isChecked() and export.action.isEnabled()
                        and not self.controller.busy and not self.controller.exports.pending)
        self.assertFalse(export.ha_choices["ha_rgb"].isChecked())
        export.action.click()
        self.wait_until(lambda: export.delivery_directory and export.delivery_directory != first)
        self.assertEqual(self.delivered(), ["Ha_对齐.tif"])

    def test_meteors_step_asks_for_frames_until_there_are_some(self):
        self.window.show()
        self.window._start.base.click()
        self.wait()
        self.controller.reference_actions.adopt_path(self.files[0])
        self.wait()
        self.window._nav_buttons["meteors"].click()
        dialog = self.window.findChild(QDialog, "addMeteorFrames")
        self.assertIsNotNone(dialog)
        add_files = dialog.files
        with mock.patch.object(QFileDialog, "getOpenFileNames", return_value=(self.files[1:3], "")):
            add_files.click()
        self.wait()
        usage = [s["usage"] for s in self.session.project["sources"]]
        self.assertEqual(usage, ["meteor", "meteor"])
        QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)
        self.window._nav_buttons["panorama"].click()
        self.window._nav_buttons["meteors"].click()
        self.assertIsNone(self.window.findChild(QDialog, "addMeteorFrames"))

    def test_the_folder_pickers_read_the_chosen_folder(self):
        folder = str(Path(self.files[0]).parent)
        with mock.patch.object(QFileDialog, "getExistingDirectory", return_value=folder):
            self.window._start.sequence.click()
        self.wait()
        self.assertEqual(len(self.session.project["sources"]), 5)
        with mock.patch.object(QFileDialog, "getExistingDirectory", return_value=folder), \
                mock.patch.object(self.controller, "import_materials") as imported:
            self.controller.choose_meteor_folder()
        self.assertEqual(len(imported.call_args.args[0]), 5)

    def test_the_base_frame_is_not_listed_as_waiting_or_failed(self):
        self.controller.start_sequence(self.files)
        self.wait()
        page = self.window._meteors
        base = next(k for k, v in page.sources.items() if v["path"].endswith("DSC_3.tif"))
        page.frames = {}
        for error in (None, "no common stars"):
            if error:
                page.sources = {k: {**v, "status": "待处理", "error": error} for k, v in page.sources.items()}
            _, missing, failed, _, _ = page.stitch_review_state()
            listed = failed if error else missing
            self.assertEqual(len(listed), 4 if not error else 5 - 1)
            self.assertNotIn(base, missing + failed)

    def test_a_drop_on_base_uploads_one_photo_and_stitches_several(self):
        self.window.show()
        self.window._start.base.click()
        self.wait()

        def drop(paths):
            mime = QtCore.QMimeData()
            mime.setUrls([QtCore.QUrl.fromLocalFile(str(p)) for p in paths])
            position = self.window.rect().center()
            for event_type in (QtGui.QDragEnterEvent, QtGui.QDropEvent):
                event = event_type(position, QtCore.Qt.CopyAction, mime, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)
                self.app.sendEvent(self.window.windowHandle(), event)
            self.assertIsNone(self.app.activeModalWidget())
            self.wait()

        drop(self.files[:1])
        self.assertEqual(Path(self.session.project["reference"]).name, "DSC_5.tif")
        self.assertEqual(self.session.project.get("sources", []), [])
        drop(self.files[1:3])
        self.assertEqual([s["usage"] for s in self.session.project["sources"]], ["base", "base"])

    def test_a_step_list_switches_a_photo_between_base_and_meteor_use(self):
        self.controller.import_materials(self.files[:3], "meteor")
        self.wait()

        def usage():
            return {s["id"]: s["usage"] for s in self.session.project["sources"]}

        def choose(tools, source_id, text):
            action = next(a for a in tools.menu_for([source_id]).actions() if a.text() == text)
            action.trigger()

        source_id = next(iter(usage()))
        choose(self.window._meteors.inspector.lists.frame_tools, source_id, "改作底图照片")
        self.assertEqual(usage()[source_id], "base")
        self.assertEqual(self.window._panorama.photos.count(), 1)
        choose(self.window._panorama.photo_tools, source_id, "改作流星照片")
        self.assertEqual(usage()[source_id], "meteor")
        self.assertEqual(self.window._panorama.photos.count(), 0)

    def test_a_selection_is_unticked_and_removed_as_one_undo_step_each(self):
        self.controller.start_sequence(self.files)
        self.wait()
        self.window._navigate("meteors")
        frames, tools = self.window._meteors.inspector.lists.frames, self.window._meteors.inspector.lists.frame_tools

        def act(text):
            next(a for a in tools.menu_for(frames.selected_keys()).actions() if a.text() == text).trigger()

        ids = [s["id"] for s in self.session.project["sources"]]
        frames.topLevelItem(0).setSelected(True)
        self.assertEqual(frames.selected_keys(), ids)
        frames.topLevelItem(0).child(0).setSelected(False)
        act(f"取消勾选所选 {len(ids) - 1} 张")
        self.assertEqual(frames.states(), {key: key == ids[0] for key in ids})
        self.session.history_step()
        self.controller._refresh()
        self.assertEqual(frames.states(), dict.fromkeys(ids, True))
        frames.topLevelItem(0).setCheckState(0, QtCore.Qt.Unchecked)  # the folder's own box
        self.assertEqual(frames.states(), dict.fromkeys(ids, False))
        with mock.patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.No):
            tools.remove_selected()
        self.assertEqual(frames.count(), len(ids))
        with mock.patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.Yes):
            tools.remove_selected()
        self.assertEqual([s["id"] for s in self.session.project["sources"]], ids[:1])
        self.assertTrue(all(Path(path).exists() for path in self.files))
        self.session.history_step()
        self.assertEqual([s["id"] for s in self.session.project["sources"]], ids)

    def test_sequence_frames_can_be_removed_on_the_base_step(self):
        self.controller.start_sequence(self.files)
        self.wait()
        card = self.window._panorama.sequence
        self.assertEqual((card.photos.count(), card.frames.count()), (len(self.files), len(self.files)))
        card.photos.topLevelItem(0).child(0).setSelected(True)
        with mock.patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.Yes):
            card.tools.remove_selected()
        self.assertEqual((card.photos.count(), card.frames.count()), (len(self.files) - 1, len(self.files) - 1))
        card.photos.topLevelItem(0).child(0).setCheckState(0, QtCore.Qt.Unchecked)
        self.assertEqual([s["meteor_enabled"] for s in self.session.project["sources"]].count(False), 1)

    def test_export_base_writes_the_base_only_with_accepted_meteors(self):
        self.controller.start_sequence(self.files)
        self.wait()
        active = self.session._active
        for document in (active.original, active.loaded):
            document["sources"][0]["polygons"] = [[[5, 5], [25, 5], [25, 9]]]
        active.changed()
        self.controller._refresh()
        self.window._navigate("panorama")
        self.window._panorama.export_base.click()
        export = self.window._export
        self.wait_until(lambda: not self.controller.busy and not self.controller.exports.pending
                        and bool(self.session.export_status.get("inspection")))
        self.assertTrue(self.session.export_status["has_meteors"])
        self.assertFalse(self.session.export_status["include_meteors"])
        with mock.patch.object(QFileDialog, "getExistingDirectory", return_value=str(self.folder)):
            export.choose_directory.click()
        self.wait_until(lambda: export.action.isEnabled() and not self.controller.busy)
        export.action.click()
        self.wait_until(lambda: bool(export.delivery_directory))
        self.assertEqual(self.delivered(), ["全景底图.tif"])
        self.window._nav_buttons["meteors"].click()  # moving on puts the ticks back
        self.wait()
        self.window._nav_buttons["export"].click()  # Review & Export is where meteors are delivered
        self.wait()
        status = self.session.export_status
        self.assertTrue(status["include_meteors"])
        self.assertFalse(status["base_tif"])

    def test_a_folder_dropped_on_start_is_a_sequence(self):
        mime = QtCore.QMimeData()
        mime.setUrls([QtCore.QUrl.fromLocalFile(str(Path(self.files[0]).parent))])
        requested = QtTest.QSignalSpy(self.window.sequence_files_requested)
        self.window.show()
        self.app.processEvents()
        position = self.window.rect().center()
        for event_type in (QtGui.QDragEnterEvent, QtGui.QDropEvent):
            event = event_type(position, QtCore.Qt.CopyAction, mime, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier)
            self.app.sendEvent(self.window.windowHandle(), event)
        self.assertEqual(len(requested), 1)
        self.assertIsNone(self.app.activeModalWidget())
        self.wait()


if __name__ == "__main__":
    unittest.main()
