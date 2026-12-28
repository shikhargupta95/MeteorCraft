"""Hα background jobs: registration bookkeeping, previews, adoption artefacts and stale-input refusals."""
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import tifffile

from meteor_align import ha_adoption, ha_image, ha_panorama, ha_recipe, ha_reference, ha_registration
from meteorcraft_ui.backend.ha_output import file_signature
from meteorcraft_ui.ui import ha_jobs
from tests.tempcache import cache_root

SETTINGS = {"strength": 50, "protection": 50, "suppress_background": False, "overlap": "max"}


class Base(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory(dir=cache_root())
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name).resolve()
        self.base = self.tiff("base", np.full((300, 400, 3), 100, np.uint8))

    def tiff(self, name, pixels, **options):
        path = self.folder / f"{name}.tif"
        tifffile.imwrite(path, pixels, **options)
        return path

    def layer(self, name="ha", mode="estimate", **extra):
        path = self.tiff(name, np.full((300, 400), 3000, np.uint16))
        return dict(path=str(path), mode=mode, signature=file_signature(path), model={"kind": "identity"}, **extra)

    def patched(self, module, name, **kwargs):
        patcher = patch.object(module, name, **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()


class ThreadTests(Base):
    def test_job_keeps_result_error_and_cancellation_apart(self):
        job = ha_jobs.HaJob(None, lambda cancelled, report: (report("步骤", 1, 2), 7)[1], self.folder)
        seen = []
        job.progress.connect(lambda *args: seen.append(args))
        job.run()
        self.assertEqual((job.result, job.error, seen), (7, "", [("步骤", 1, 2)]))

        def fail(cancelled, report):
            raise ValueError
        job = ha_jobs.HaJob(None, fail)
        job.run()
        self.assertEqual(job.error, "ValueError")

        def stop(cancelled, report):
            raise InterruptedError
        job = ha_jobs.HaJob(None, stop)
        job.run()
        self.assertTrue(job.cancel.is_set())
        self.assertEqual(job.error, "")

    def test_live_preview_always_answers(self):
        for operation, expected in ((lambda c: 5, (5, "")),
                                    (lambda c: (_ for _ in ()).throw(InterruptedError()), (None, "")),
                                    (lambda c: (_ for _ in ()).throw(OSError("读")), (None, "读"))):
            relay = ha_jobs.LiveResult()
            job = ha_jobs.LivePreview(operation, self.folder, relay)
            self.assertIs(job.result, relay)  # the runnable must not own a QObject (it is freed on a pool thread)
            seen = []
            relay.finished.connect(lambda cancel, images, error: seen.append((images, error)))
            job.run()
            self.assertEqual(seen, [expected])


class RegisterTests(Base):
    def setUp(self):
        super().setUp()
        self.patched(ha_image, "base_size", return_value=(400, 300))
        self.patched(ha_image, "ha_size", return_value=(400, 300))
        self.coverage = self.patched(ha_image, "coverage_info",
                                     return_value=dict(ratio=.5, center=(1, 2), bbox=(0, 0, 3, 4)))
        self.prepare = self.patched(ha_registration, "prepare_target", return_value="target")
        self.register = self.patched(ha_registration, "register",
                                     return_value=({"kind": "affine"}, {"rms": 1}))

    def run_layers(self, layers, cancelled=lambda: False, record=None, **kwargs):
        messages = []
        size, updates = ha_jobs.register_layers(self.base, record, layers, cancelled,
                                                lambda *a: messages.append(a[0]), **kwargs)
        self.assertEqual(size, (400, 300))
        return updates

    def test_each_layer_reports_ready_or_failed(self):
        changed = self.layer("changed")
        changed["signature"] = [0, 0]
        updates = self.run_layers([self.layer("a"), self.layer("b", "identity"), changed])
        self.assertEqual([u["status"] for u in updates], ["ready", "ready", "failed"])
        self.assertEqual(updates[0]["model"], {"kind": "affine"})
        self.assertEqual(updates[1]["model"], {"kind": "identity"})
        self.assertEqual(updates[0]["coverage"]["center"], [1, 2])
        self.assertIn("移动或修改", updates[2]["error"])
        self.prepare.assert_called_once()

    def test_wrong_size_no_coverage_and_unusable_target(self):
        ha_image.ha_size.return_value = (10, 10)
        self.coverage.return_value = dict(ratio=0)
        updates = self.run_layers([self.layer("a", "identity"), self.layer("b")])
        self.assertIn("像素尺寸", updates[0]["error"])
        self.assertIn("没有有效覆盖", updates[1]["error"])
        self.prepare.side_effect = ValueError("星太少")
        updates = self.run_layers([self.layer("c"), self.layer("d")])
        self.assertEqual([u["error"] for u in updates], ["星太少", "星太少"])
        self.assertEqual(self.prepare.call_count, 2)  # one per run, not one per layer

    def test_cancellation_stops_without_recording_the_layer(self):
        self.assertEqual(self.run_layers([self.layer()], cancelled=lambda: True), [])
        self.prepare.side_effect = InterruptedError
        self.assertEqual(self.run_layers([self.layer()]), [])
        self.prepare.side_effect = None
        state = {"stop": False}

        def fail(*args, **kwargs):
            state["stop"] = True
            raise ValueError("中断时的错误")
        self.register.side_effect = fail
        self.assertEqual(self.run_layers([self.layer()], cancelled=lambda: state["stop"]), [])

    def test_base_change_during_processing_is_fatal(self):
        with self.assertRaisesRegex(ValueError, "固定底图已变化"):
            self.run_layers([self.layer()], expected_base=[1, 1])

    def test_panorama_registration_refines_and_falls_back_to_manual_pairs(self):
        panorama = MagicMock(native=(400, 300))
        self.patched(ha_panorama, "Panorama", return_value=panorama)
        self.patched(ha_panorama, "coarse", return_value=({"kind": "coarse"}, {}, "seeds"))
        refine = self.patched(ha_panorama, "refine", side_effect=ValueError("星点不足"))
        manual = self.patched(ha_panorama, "manual_fine", return_value=({"kind": "manual"}, {}))
        sampler = MagicMock()
        sampler.views.return_value = {"composite": "pixels"}
        self.patched(ha_recipe, "make_recipe", return_value="recipe")
        self.patched(ha_recipe, "sampling", return_value=nullcontext(sampler))
        shown = []
        updates = self.run_layers([self.layer("a", pairs=[(1, 2)]), self.layer("b")], record={"r": 1},
                                  settings=SETTINGS, provisional=shown.append)
        self.assertEqual(updates[0]["model"], {"kind": "manual"})
        self.assertEqual(updates[1]["error"], "星点不足")
        self.assertEqual([row[0] for row in shown], ["pixels", "pixels"])
        manual.assert_called_once()
        self.assertEqual(refine.call_count, 2)


class ImageTests(Base):
    def test_raw_preview_keeps_alpha_and_reduces_to_8_bit(self):
        rgb = self.tiff("rgb", np.full((20, 30, 3), 100, np.uint8), photometric="rgb")
        image = ha_jobs.raw_preview(dict(path=str(rgb), signature=file_signature(rgb)), lambda: False)
        self.assertEqual(image.shape, (20, 30, 3))
        gray = self.layer("g")
        self.assertEqual(ha_jobs.raw_preview(gray, lambda: False)[0, 0], 3000 >> 8)
        alpha = np.full((20, 30, 2), 65535, np.uint16)
        alpha[..., 0] = 25600
        path = self.tiff("alpha", alpha, photometric="minisblack", planarconfig="contig",
                         extrasamples="unassalpha")
        image = ha_jobs.raw_preview(dict(path=str(path), signature=file_signature(path)), lambda: False)
        self.assertEqual(image[0, 0].tolist(), [100, 100, 100, 255])
        with self.assertRaises(InterruptedError):
            ha_jobs.raw_preview(gray, lambda: True)

    def test_manual_region_crops_around_the_point_inside_the_image(self):
        layer = self.layer()
        image, box = ha_jobs.manual_region(self.base, layer, "ha", (0, 0), lambda: False)
        self.assertEqual((box, image.shape), ((0, 0, 192, 192), (192, 192)))
        image, box = ha_jobs.manual_region(self.base, layer, "base", (399, 299), lambda: False)
        self.assertEqual((box, image.shape), ((208, 108, 400, 300), (192, 192, 3)))
        for answers in ([True], [False, True]):
            state = iter(answers)
            with self.assertRaises(InterruptedError):
                ha_jobs.manual_region(self.base, layer, "base", (5, 5), lambda: next(state))

    def test_manual_images_downscale_large_signals(self):
        self.patched(ha_image, "read_ha", return_value=np.tile(np.arange(4000, dtype=np.uint16), (1000, 1)))
        self.patched(ha_image, "preview_composite", return_value="target")
        self.patched(ha_image, "base_size", return_value=(400, 300))
        _, source, size, target, base_size = ha_jobs.manual_images(self.base, self.layer(), lambda: False)
        self.assertEqual((source.shape, size, target, base_size), ((500, 2000), (4000, 1000), "target", (400, 300)))
        self.assertEqual((source.min(), source.max()), (0, 255))


class AdoptTests(Base):
    def binding(self):
        return {"image_signature": [str(self.base), *file_signature(self.base)]}

    def test_external_base_writes_plane_and_preview(self):
        def export(base, pairs, plane, **options):
            plane.write_bytes(b"plane")
        self.patched(ha_image, "base_size", return_value=(400, 300))
        self.patched(ha_image, "export_composite", side_effect=export)
        self.patched(ha_adoption, "base_preview", return_value=np.zeros((4, 4, 3), np.uint8))
        arguments = (self.base, [self.layer()], SETTINGS, None, self.binding(), self.folder, {"d": 1})
        effect = ha_jobs.adopt_effect(*arguments, lambda: False)
        self.assertEqual((effect["size"], effect["draft"]), ([400, 300], {"d": 1}))
        adopted = self.folder / "ha-adopted"
        self.assertEqual(sorted(p.suffix for p in adopted.iterdir()), [".png", ".tif"])
        for path in adopted.iterdir():
            path.unlink()
        with self.assertRaises(InterruptedError):
            ha_jobs.adopt_effect(*arguments, lambda: True)
        self.assertEqual(list(adopted.iterdir()), [])

    def test_panorama_base_stores_ownership_and_cleans_up_on_failure(self):
        ref = MagicMock(native=(400, 300), path=self.base)
        ref.seams.serialize.return_value = b"seams"
        self.patched(ha_panorama, "Panorama", return_value=ref)
        self.patched(ha_recipe, "make_recipe", side_effect=lambda *a: {"panorama": {}})
        sampler = MagicMock()
        sampler.views.return_value = {"composite": np.zeros((4, 4, 3), np.uint8)}
        sampling = self.patched(ha_recipe, "sampling", return_value=nullcontext(sampler))
        arguments = (self.base, [self.layer()], SETTINGS, {"r": 1}, self.binding(), self.folder, {})
        effect = ha_jobs.adopt_effect(*arguments, lambda: False)
        owner = effect["panorama"]["preview_ownership"][0]
        self.assertEqual(Path(owner).read_bytes(), b"seams")
        self.assertTrue(Path(effect["preview"][0]).is_file())
        before = set((self.folder / "ha-adopted").iterdir())
        sampling.side_effect = MemoryError
        with self.assertRaises(MemoryError):
            ha_jobs.adopt_effect(*arguments, lambda: False)
        self.assertEqual(set((self.folder / "ha-adopted").iterdir()), before)


class RenderTests(Base):
    def setUp(self):
        super().setUp()
        self.size = self.patched(ha_image, "base_size", return_value=(400, 300))
        self.patched(ha_image, "preview_composite", return_value="base-only")
        self.views = self.patched(ha_image, "preview_views", return_value={"composite": 1})

    def test_without_current_layers_only_the_base_is_shown(self):
        stale = self.layer()
        stale["signature"] = [0, 0]
        images, size, base_inputs, inputs = ha_jobs.render_preview(self.base, [stale], SETTINGS, lambda: False)
        self.assertEqual((images, size), ({"base": "base-only"}, (400, 300)))
        self.assertEqual(dict(base_inputs), {str(self.base): file_signature(self.base)})
        self.size.return_value = (4000, 3000)
        self.assertEqual(ha_jobs.render_preview(self.base, [], SETTINGS, lambda: False, small_only=True), ())

    def test_current_layers_are_composited_and_listed_as_inputs(self):
        layer = self.layer()
        mask = self.tiff("mask", np.zeros((3, 4), np.uint8))
        images, _, _, inputs = ha_jobs.render_preview(self.base, [layer], dict(SETTINGS, mask_path=str(mask)),
                                                      lambda: False)
        self.assertEqual(images, {"composite": 1})
        self.assertIn(layer["path"], dict(inputs))
        self.assertIn(str(mask), dict(inputs))

        def touch(*args, **kwargs):
            Path(layer["path"]).write_bytes(b"changed")
            return {}
        self.views.side_effect = touch
        with self.assertRaisesRegex(ValueError, "文件发生变化"):
            ha_jobs.render_preview(self.base, [layer], SETTINGS, lambda: False)

    def test_panorama_preview_uses_the_recipe_and_returns_a_detail_source(self):
        record = dict(image_signature=[str(self.base), *file_signature(self.base)],
                      stitch_geometry=dict(pto=[str(self.base), *file_signature(self.base)], sources=[]))
        self.patched(ha_panorama, "Panorama", return_value=SimpleNamespace(native=(800, 600)))
        self.patched(ha_recipe, "make_recipe", return_value="recipe")
        self.patched(ha_recipe, "dependencies", return_value=[])
        sampler = MagicMock()
        sampler.views.return_value = {"composite": 2}
        self.patched(ha_recipe, "sampling", return_value=nullcontext(sampler))
        self.patched(ha_adoption, "base_preview", return_value="adopted")
        detail = self.patched(ha_panorama, "DetailSource", return_value="detail")
        result = ha_jobs.render_preview(self.base, [self.layer()], SETTINGS, lambda: False, record=record,
                                        want_detail=True)
        self.assertEqual((result[0], result[1], result[-1]), ({"composite": 2}, (800, 600), "detail"))
        result = ha_jobs.render_preview(self.base, [], SETTINGS, lambda: False, record=record)
        self.assertEqual(result[0], {"base": "adopted"})
        record["stitch_geometry"]["pto"] = [str(self.base), 1, 1]
        with self.assertRaisesRegex(ValueError, "固定底图已变化"):
            ha_jobs.render_preview(self.base, [], SETTINGS, lambda: False, record=record)

    def test_blink_and_native_size_forward_the_model(self):
        blink = self.patched(ha_image, "preview_blink", return_value="blink")
        layer = self.layer(mode="estimate")
        self.assertEqual(ha_jobs.blink_images(self.base, layer, (1, 2), lambda: False), "blink")
        self.assertEqual(blink.call_args.args[2], {"kind": "identity"})
        self.patched(ha_panorama, "Panorama", return_value=SimpleNamespace(native=(9, 8)))
        self.assertEqual(ha_jobs.native_size({"r": 1}, lambda: False), (9, 8))


if __name__ == "__main__":
    unittest.main()
