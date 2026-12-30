"""HaPage state handling: layer edits, previews, registration results, region and sample picking, adoption."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest
from unittest.mock import MagicMock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt5 import QtCore, QtWidgets

from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui import ha as ha_module, ha_jobs
from meteorcraft_ui.ui.ha import HaPage, _state_from
from meteorcraft_ui.ui.theme import apply_theme
from tests.tempcache import cache_root

PIXELS = np.zeros((60, 80, 3), np.uint8)
COVERAGE = {"ratio": .5, "bbox": [0, 0, 80, 60], "center": [40, 30],
            "outlines": [[[0, 0], [80, 0], [80, 60], [0, 60]]]}


class PageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        apply_theme(cls.app)

    def setUp(self):
        folder = TemporaryDirectory(dir=cache_root())
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name).resolve()
        self.base = self.file("base.tif")
        self.layers = [self.file("a.tif"), self.file("b.tif")]
        self.page = HaPage()
        self.page.resize(900, 600)
        self.page.show()
        self.addCleanup(self.close_page)
        self.messages = []
        patch.object(self.page, "_message", self.messages.append).start()
        self.addCleanup(patch.stopall)
        self.saved = []
        self.page.state_changed.connect(self.saved.append)
        self.render = patch.object(ha_jobs, "render_preview", side_effect=self.fake_render).start()

    def close_page(self):
        self.page._initial_preview_timer.stop()
        self.wait()
        self.page.close()
        QtCore.QThreadPool.globalInstance().waitForDone()  # thumbnail readers hold the fixture files open
        self.page.deleteLater()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)

    def file(self, name):
        path = self.folder / name
        path.write_bytes(name.encode())
        return path

    def fake_render(self, path, layers, settings, cancelled, **kwargs):
        images = {"base": PIXELS}
        if layers:
            images.update(composite=PIXELS, emission=PIXELS)
        return images, (80, 60), ((str(path), ha_jobs.file_signature(path)),), ()

    def state(self, ready=True, **extra):
        rows = []
        for path in self.layers:
            row = dict(path=str(path), signature=ha_jobs.file_signature(path))
            if ready:
                row.update(status="ready", model={"kind": "identity"}, coverage=COVERAGE)
            rows.append(row)
        base = {"kind": "external", "path": str(self.base), "signature": ha_jobs.file_signature(self.base)}
        return dict({"base": base, "layers": rows}, **extra)

    def open(self, state=None):
        self.page.set_context(self.folder / "p.mcproj", state or self.state(), None, files_dir=self.folder)
        self.page._initial_preview_timer.stop()

    def wait(self):
        deadline = time.monotonic() + 30
        while self.page.busy:
            self.assertLess(time.monotonic(), deadline)
            self.app.processEvents()
            time.sleep(.005)

    def layer(self, index=0):
        return self.page._state["layers"][index]

    def preview(self, view="composite"):
        self.page._preview(view)
        self.wait()

    def test_saved_state_is_sanitized(self):
        state = _state_from({"layers": [None, {"path": ""}, {"path": "x"}, {"path": "x"}],
                             "settings": {"strength": 500, "region": [5, 5, 1, 1], "project_mask": True},
                             "base": {"kind": "other"}})
        self.assertEqual([row["path"] for row in state["layers"]], ["x"])
        self.assertEqual((state["settings"]["strength"], state["settings"]["region"],
                          state["settings"]["project_mask"], state["base"]), (100, None, False, None))
        pairs = [{"source": [1, 2], "target": [3, 4]}]
        state = _state_from({"layers": [{"path": "y", "status": "failed", "pairs": pairs, "metrics": {},
                                         "error": "e"}]})
        self.assertEqual((state["layers"][0]["status"], state["layers"][0]["pairs"], state["layers"][0]["error"]),
                         ("failed", pairs, "e"))

    def test_layer_edits_persist(self):
        self.open()
        self.page._set_include(self.layer(), False)
        self.assertFalse(self.saved[-1]["layers"][0]["include"])
        count = len(self.saved)
        self.page._set_include(self.layer(), False)
        self.assertEqual(len(self.saved), count)
        self.page._set_identity()
        self.assertEqual((self.layer()["mode"], self.layer()["status"]), ("identity", "pending"))
        self.page._set_identity()
        self.assertEqual(self.layer()["mode"], "register")
        self.page.step_photo(1)
        self.assertEqual(self.page._photo_index, 1)
        self.page.step_photo(5)
        self.page._set_separation(50)
        self.page._set_separation(70)
        self.assertEqual(self.layer(1)["separation"], 70)
        paths, count = [row["path"] for row in self.page._state["layers"]], len(self.saved)
        self.page._photo_action("untick", "ha", paths)
        self.assertEqual(([row["include"] for row in self.page._state["layers"]], len(self.saved)),
                         ([False, False], count + 1))
        self.page._photo_index = 1
        with patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.Yes):
            self.page._photo_action("remove", "ha", paths[:1])  # the photo being viewed stays in view
        self.assertEqual((self.page._current_layer()["path"], self.page._photo_index), (paths[1], 0))

    def test_importing_adds_new_and_replaces_changed_files(self):
        self.open()
        extra = self.file("c.tif")
        with patch.object(QtWidgets.QFileDialog, "getOpenFileNames", return_value=([str(extra)], "")):
            self.page._add_layers()
        self.assertEqual(len(self.page._state["layers"]), 3)
        count = len(self.saved)
        self.page._import_layers([str(extra)])
        self.page._import_layers([])
        self.assertEqual(len(self.saved), count)
        self.layers[0].write_bytes(b"rewritten file")
        self.page._import_layers([str(self.layers[0])])
        self.assertEqual(self.layer()["status"], "pending")
        requested = []
        self.page.import_requested.connect(requested.append)
        self.page._import_layers(["z.tif"])
        self.assertEqual(requested, [["z.tif"]])

    def test_settings_and_mask_choices(self):
        self.open()
        mask = self.file("m.tif")
        with patch.object(QtWidgets.QFileDialog, "getOpenFileName", return_value=(str(mask), "")):
            self.page._choose_mask()
        self.assertEqual(self.page._state["settings"]["mask_path"], str(mask))
        self.page._set_setting("project_mask", True)
        self.assertIsNone(self.page._state["settings"]["mask_path"])
        self.page._set_setting("mask_path", str(mask))
        self.assertFalse(self.page._state["settings"]["project_mask"])
        self.page._set_setting("strength", 10)
        self.assertEqual(self.saved[-1]["settings"]["strength"], 10)

    def test_preview_is_rendered_once_then_served_from_cache(self):
        self.open()
        self.preview()
        self.assertEqual(self.page._overview[1], "composite")
        self.preview()
        self.assertEqual(self.render.call_count, 1)
        self.assertIn("正在查看", self.messages[-1])
        self.preview("emission")
        self.assertEqual(self.page._preview_mode, "emission")
        self.page._select_preview("composite")
        self.wait()
        self.base.write_bytes(b"replaced base image")
        self.preview()
        self.assertEqual(self.messages[-1], "固定底图已变化或不可用，请重新选择。")
        self.assertIsNone(self.page._overview)

    def test_live_preview_results(self):
        self.open()
        status = self.page.preview_status
        with patch.object(status, "dismiss") as dismiss, patch.object(status, "show_done") as done:
            token = self.page._live_cancel = MagicMock()
            self.page._live_preview_ready(MagicMock(), None, "stale answer")
            self.page._live_preview_ready(token, None, "渲染失败")
            self.assertEqual(self.messages[-1], "渲染失败")
            self.page._live_cancel = token
            self.page._live_preview_ready(token, None, "")
            self.page._live_cancel = token
            self.page._live_preview_ready(token, ("composite", [], ({},)), "")
            self.assertEqual(self.messages[-1], "预览素材已变化，请更新预览。")
            self.assertEqual(dismiss.call_count, 3)
            layers = [self.page._preview_layer(self.layer())]
            self.page._live_cancel = token
            result = self.fake_render(self.base, layers, {}, None)
            self.page._live_preview_ready(token, ("composite", layers, result), "")
            done.assert_called_once_with()
        self.assertEqual(self.page._overview[1], "composite")

    def test_live_preview_runs_for_the_current_mode(self):
        self.open()
        self.page._preview_mode = "emission"
        self.assertEqual(self.page._live_layers(), [self.layer()])
        self.page._set_separation(80)
        self.assertTrue(self.page._live_timer.isActive())
        self.page._run_live_preview()
        self.page._live_pool.waitForDone(10000)
        for _ in range(20):
            self.app.processEvents()
        self.assertEqual(self.page._overview[1], "emission")
        self.page._set_include(self.layer(), False)
        self.page._set_include(self.layer(1), False)
        self.page._preview_mode = "composite"
        self.page._schedule_live_preview()
        self.page._run_live_preview()
        self.assertIsNone(self.page._live_cancel)

    def test_registration_merges_results_and_previews(self):
        self.open(self.state(ready=False))
        updates = [dict(path=str(self.layers[0]), status="ready", model={"kind": "identity"}, coverage=COVERAGE),
                   dict(path=str(self.layers[1]), status="failed", error="星少")]
        with patch.object(ha_jobs, "register_layers", return_value=((80, 60), updates)):
            self.page._register_pending()
            self.wait()
        self.assertEqual([row["status"] for row in self.page._state["layers"]], ["ready", "failed"])
        self.assertIn("1 张对齐，1 张处理失败", " ".join(self.messages))
        self.assertEqual(self.saved[-1]["layers"][1]["error"], "星少")
        # only unready layers are retried
        with patch.object(self.page, "_register") as register:
            self.page._register_pending()
        self.assertEqual([row["path"] for row in register.call_args.args[0]], [str(self.layers[1])])

    def test_job_failure_and_cancel_are_reported(self):
        self.open()
        failed = []
        self.page.task_failed.connect(failed.append)
        self.render.side_effect = ValueError("内存不足")
        self.preview()
        self.assertEqual((failed, self.messages[-1]), (["内存不足"], "内存不足"))

        def interrupted(*args, **kwargs):
            self.page.cancel()
            raise InterruptedError
        self.render.side_effect = interrupted
        self.preview()
        self.assertEqual(self.messages[-1], "任务已取消。")
        self.page.cancel()

    def test_raw_view_of_an_unregistered_photo(self):
        self.open(self.state(ready=False))
        with patch.object(ha_jobs, "raw_preview", return_value=PIXELS):
            self.preview("emission")
        self.assertEqual(self.page._overview[1], "raw")
        self.assertEqual(self.messages[-1], "正在查看当前 Hα 原图。")

    def test_region_and_sample_picking_on_the_canvas(self):
        self.open()
        self.preview()
        self.page._select_region()
        self.assertTrue(self.page._selecting_region)
        self.page._canvas_point(0, 0)
        self.page._canvas_point(1, 1)
        self.assertEqual(self.page._state["settings"]["region"], [0, 0, 80, 60])
        self.page._clear_region()
        self.assertIsNone(self.page._state["settings"]["region"])
        self.page._select_region()
        self.page._select_region()
        self.assertEqual(self.messages[-1], "已取消框选。")
        self.page._canvas_point(.5, .5)
        self.assertEqual(self.page._point, ha_module.image_point(.5, .5, (80, 60)))
        self.page._select_samples()
        self.assertEqual(self.page._sampling_path, str(self.layers[0]))
        with patch.object(self.page.image, "coverage_contains", return_value=False):
            self.page._canvas_point(.5, .5)
        self.assertEqual(self.layer()["background_samples"], [])
        with patch.object(self.page.image, "coverage_contains", return_value=True):
            self.page._add_sample([10, 10])
        self.assertEqual(self.layer()["background_samples"], [[10, 10]])
        self.page._clear_samples()
        self.assertEqual(self.layer()["background_samples"], [])
        self.page._sampling_path = "other"
        self.page._add_sample([1, 1])
        self.assertIsNone(self.page._sampling_path)
        self.page._select_samples()
        self.page._select_samples()
        self.assertIn("已结束选点", self.messages[-1])

    def test_blink_compares_base_and_layer_pixels(self):
        self.open()
        self.preview()
        with patch.object(ha_jobs, "blink_images", return_value=(PIXELS, PIXELS + 9, (3, 4, 83, 64))) as blink:
            self.page._blink()
            self.wait()
        self.assertEqual(blink.call_args.args[2], COVERAGE["center"])
        self.assertIn("左上角 (3, 4)", " ".join(self.messages))
        first = self.page._blink_index
        self.page._tick_blink()
        self.assertNotEqual(self.page._blink_index, first)
        self.page.hide()
        self.assertIsNone(self.page._blink_frames)

    def test_adoption_needs_a_matching_target(self):
        self.open()
        self.page._adopt()
        self.assertFalse(self.page.busy)
        target = {"flavor": "external", "image": str(self.base), "size": [80, 60],
                  "image_signature": [str(self.base), *ha_jobs.file_signature(self.base)]}
        self.page.set_adoption_context(target, None)
        self.assertTrue(self.page._matches_target())
        adopted = []
        self.page.adoption_requested.connect(adopted.append)
        with patch("meteor_align.ha_adoption.reference_binding", return_value={"b": 1}), \
                patch.object(ha_jobs, "adopt_effect", return_value={"effect": 1}) as adopt:
            self.page._adopt()
            self.wait()
        self.assertEqual(adopted, [{"effect": 1}])
        self.assertEqual(len(adopt.call_args.args[1]), 2)
        self.assertTrue(self.page._draft_key())
        self.page._set_include(self.layer(), False)
        self.page._set_include(self.layer(1), False)
        self.page._adopt()
        self.assertFalse(self.page.busy)

    def test_initial_preview_loads_the_fixed_base(self):
        self.open(self.state(ready=False))
        with patch("meteor_align.ha_image.base_size", return_value=(80, 60)), \
                patch("meteor_align.ha_adoption.base_preview", return_value=PIXELS):
            self.page._initial_preview()
            self.wait()
        self.assertEqual(self.page._overview[1], "base")
        self.assertIn("固定底图预览已载入。", self.messages)
        self.page._initial_preview()
        self.assertFalse(self.page.busy)

    def test_detail_text_describes_the_registration(self):
        self.open()
        layer = dict(self.layer(), model={"kind": "local_warp"}, output="C:/x/out.tif", pairs=[{}, {}],
                     metrics={"correction_method": "local", "holdout_stars": 7, "holdout_p95_px": 1.5})
        self.page._show_layer_detail(layer, True)
        text = self.page.detail_label.text()
        for part in ("局部形变校正", "7 颗", "P95 1.50 px", "已输出 out.tif", "2 对手工星点"):
            self.assertIn(part, text)
        self.page._show_layer_detail(None, False)
        self.assertIn("选择一张", self.page.detail_label.text())

    def test_coarse_overlay_is_shown_then_replaced_on_failure(self):
        self.open(self.state(ready=False))

        def register(*args, **kwargs):
            raise ValueError("精配失败")

        def coarse(cancelled, report):
            self.page._job.provisional.emit((PIXELS, (80, 60), "a.tif"))
            time.sleep(.05)
            raise ValueError("精配失败")

        self.page._start_job("配准", coarse, lambda result: None)
        self.wait()
        self.app.processEvents()
        self.assertIn("初步叠加", " ".join(self.messages))
        self.assertIsNone(self.page._overview)

    def test_manual_pairs_are_saved_and_reregistered(self):
        self.open(self.state(ready=False))
        dialog = MagicMock()
        dialog.return_value.exec_.return_value = QtWidgets.QDialog.Accepted
        dialog.return_value.pairs = [{"source": [1, 2], "target": [3, 4]}]
        content = (self.base, "source", (80, 60), "target", (80, 60))
        with patch.object(ha_jobs, "manual_images", return_value=content), \
                patch.object(ha_module, "ManualPairsDialog", dialog), \
                patch.object(self.page, "_register") as register:
            self.page._manual()
            self.wait()
            self.assertEqual(self.layer()["pairs"], dialog.return_value.pairs)
            register.assert_called_once()
            read_region = dialog.call_args.args[-1]
            with patch.object(ha_jobs, "manual_region", return_value="crop") as region:
                self.assertEqual(read_region("ha", (1, 1), lambda: False), "crop")
            region.assert_called_once()
            dialog.return_value.exec_.return_value = QtWidgets.QDialog.Rejected
            self.page._manual()
            self.wait()
        self.assertEqual(self.messages[-1], "已关闭手工对应点。")
        self.assertEqual(register.call_count, 1)

    def test_initial_preview_reports_a_changed_base(self):
        self.open(self.state(ready=False))
        failed = []
        self.page.task_failed.connect(failed.append)
        def rewritten(*args):
            self.base.write_bytes(b"rewritten while reading")
            return PIXELS

        with patch("meteor_align.ha_image.base_size", return_value=(80, 60)), \
                patch("meteor_align.ha_adoption.base_preview", rewritten):
            self.page._initial_preview()
            self.wait()
        self.assertTrue(failed and "底图" in failed[0])


if __name__ == "__main__":
    unittest.main()
