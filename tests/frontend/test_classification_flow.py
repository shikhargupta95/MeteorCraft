"""The classification review dialog and the flow that sequences classify, review and solve."""
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore, QtWidgets

from meteorcraft_ui import preparation_flow
from meteorcraft_ui.application.material_tasks import MaterialPreviewThread
from meteorcraft_ui.preparation_flow import PreparationFlow
from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui import dialogs
from meteorcraft_ui.ui.classification_review import ClassificationReview


def source(name, **extra):
    return dict({"id": name, "path": f"C:/x/{name}.tif", "usage": "meteor"}, **extra)


class Session:
    def __init__(self, sources):
        self.project = {"sources": sources}
        self.material_token = object()
        self.path = "a.mcproj"
        self.roles = []

    def set_material_role(self, source_id, role):
        if source_id == "bad":
            raise ValueError("无法写入")
        self.roles.append((source_id, role))


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


class ReviewDialogTests(Base):
    def setUp(self):
        # Keep the decode off a thread: the tests deliver `finished` themselves.
        started = patch.object(MaterialPreviewThread, "start")
        started.start()
        self.addCleanup(started.stop)

    def dialog(self, *sources):
        session = Session(list(sources))
        dialog = ClassificationReview(session, session.material_token, sources, None)
        self.addCleanup(dialog.deleteLater)
        return dialog, session

    def load(self, dialog):
        dialog.worker.finished.emit()

    def choose(self, dialog, role="sky"):
        dialog.choice.setCurrentIndex(dialog.choice.findData(role))

    def test_confirm_needs_a_loaded_preview_and_a_choice_then_advances(self):
        dialog, session = self.dialog(source("a"), source("b", content_role="ground"))
        self.choose(dialog)
        self.assertFalse(dialog.confirm.isEnabled())
        self.load(dialog)
        self.assertTrue(dialog.confirm.isEnabled())
        self.assertIn("1 / 2", dialog.photo_name.text())
        dialog.confirm.click()
        self.assertEqual(session.roles, [("a", "sky")])
        self.assertEqual((dialog.index, dialog.confirm.text()), (1, "确认并完成"))
        self.load(dialog)
        self.choose(dialog)
        dialog.confirm.click()  # already classified meanwhile: not overwritten
        self.assertEqual(session.roles, [("a", "sky")])
        self.assertEqual(dialog.result(), QtWidgets.QDialog.Accepted)

    def test_skip_errors_and_changed_materials(self):
        dialog, session = self.dialog(source("bad"), source("gone"), source("c"))
        self.load(dialog)
        self.choose(dialog)
        dialog.confirm.click()
        self.assertEqual(dialog.error.text(), "无法写入")
        dialog.skip.click()
        self.load(dialog)
        session.project["sources"].pop(1)
        self.choose(dialog)
        dialog.confirm.click()
        self.assertIn("照片已变化", dialog.error.text())
        session.material_token = object()
        dialog.confirm.click()
        self.assertEqual(dialog.result(), QtWidgets.QDialog.Rejected)

    def test_closing_waits_for_the_running_decode(self):
        dialog, _ = self.dialog(source("a"))
        dialog.show()
        dialog.reject()
        self.assertTrue(dialog.isVisible())
        self.assertFalse(dialog.isEnabled())
        self.load(dialog)
        self.assertFalse(dialog.isVisible())


class FlowTests(Base):
    def setUp(self):
        self.session = Session([source("a"), source("b", classification_suggestion={"role": "sky"}),
                                source("c", content_role="sky"), source("off", meteor_enabled=False)])
        self.window = Mock()
        self.controller = SimpleNamespace(busy=False, _refresh=Mock())
        self.processing = Mock(controller=self.controller, session=self.session, window=self.window)
        self.processing.start.return_value = True
        self.flow = PreparationFlow(self.processing)

    def started(self):
        call = self.processing.start.call_args
        return call.args[0], call.kwargs["source_ids"]

    def done(self, kind, **result):
        request = {"token": self.session.material_token, "kind": kind}
        return self.flow.completed(request, dict(state="completed", **result))

    def test_import_classifies_only_the_new_unclassified_photos(self):
        self.flow.classify_import("base", ["a"])
        self.processing.start.assert_not_called()
        self.flow.classify_import("meteor", ["a", "c"])
        self.assertEqual(self.started(), ("classify", {"a"}))
        self.flow.recheck_classification("meteor")  # one flow at a time
        self.assertEqual(self.processing.start.call_count, 1)
        self.flow._end()
        self.flow.classify_import("meteor", ["c"])
        self.assertIsNone(self.flow._token)
        self.flow.recheck_classification("meteor")
        self.assertEqual(self.started(), ("classify", None))

    def test_a_job_that_cannot_start_ends_the_flow(self):
        self.processing.start.return_value = False
        self.flow.recheck_classification("meteor")
        self.assertIsNone(self.flow._token)

    def test_review_classifies_missing_suggestions_then_opens_the_dialog(self):
        self.flow.review_materials("meteor")
        self.assertEqual(self.started(), ("classify", {"a"}))
        with patch.object(preparation_flow, "ClassificationReview") as dialog:
            self.assertTrue(self.done("classify", items=[{"id": "a", "state": "review"},
                                                         {"id": "b", "state": "failed", "message": "坏"}]))
        self.assertEqual([s["id"] for s in dialog.call_args.args[2]], ["a", "b"])
        dialog.return_value.exec_.assert_called_once_with()
        self.assertIn("1 张照片未能自动分类", self.window.show_error.call_args.args[0])
        self.assertFalse(self.controller.busy)
        self.assertIsNone(self.flow._token)
        self.processing.flush_pending.assert_called_once_with()

    def test_review_without_missing_suggestions_opens_directly(self):
        self.session.project["sources"].pop(0)
        with patch.object(preparation_flow, "ClassificationReview") as dialog:
            self.flow.review_materials("meteor")
        self.assertEqual([s["id"] for s in dialog.call_args.args[2]], ["b"])
        self.processing.start.assert_not_called()

    def test_unrelated_cancelled_and_solve_results(self):
        self.assertFalse(self.done("classify"))
        self.flow.recheck_classification("meteor")
        self.assertFalse(self.done("solve"))
        self.assertTrue(self.flow.completed({"token": self.session.material_token, "kind": "classify"},
                                            {"state": "cancelled"}))
        self.assertIsNone(self.flow._token)
        self.flow._begin("position", "meteor")
        self.flow._run("solve")
        self.assertFalse(self.done("solve"))
        self.flow._begin("recheck", "meteor")
        self.flow._run("classify")
        self.assertTrue(self.flow.completed({"token": self.session.material_token, "kind": "classify"},
                                            {"state": "failed"}))
        self.assertIsNone(self.flow._token)

    def test_settings_result_prompts_only_when_values_are_missing(self):
        self.flow._begin("position", "meteor")
        self.flow._run("settings")
        self.assertTrue(self.done("settings", settings={"f": 20}))
        self.assertEqual(self.processing.start.call_args.args[0], "solve")
        self.assertEqual(self.processing.start.call_args.kwargs["settings"], {"f": 20})
        for answer, expected in ((QtWidgets.QDialog.Rejected, None), (QtWidgets.QDialog.Accepted, {"f": 14})):
            self.flow._end()
            self.processing.start.reset_mock()
            self.flow._begin("position", "meteor")
            self.flow._run("settings")
            with patch.object(dialogs, "SolverSettingsDialog") as dialog:
                dialog.return_value.exec_.return_value = answer
                dialog.return_value.result_settings.return_value = {"f": 14}
                self.done("settings", settings={}, missing=["f"])
            if expected is None:
                self.assertIsNone(self.flow._token)
                self.assertEqual(self.processing.start.call_count, 1)
            else:
                self.assertEqual(self.processing.start.call_args.kwargs["settings"], expected)


if __name__ == "__main__":
    unittest.main()
