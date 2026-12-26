"""Compositing on a single-photo base: unaltered base, preview = export, the base's own frame, lens range."""
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import imagecodecs
import numpy as np
from PIL import ImageCms
import tifffile

from meteor_align import cloud_occlusion, formal_meteor_export as formal, project, target_sky
from meteor_align.meteor_background import srgb_to_linear
from meteor_align.meteor_viewport import MeteorViewportSource
from meteor_align.panorama_output import normalize
from meteor_align.stitch_meteor import base_identity, chart_rays, forward, is_base_frame
from meteor_align.stitch_meteor_layer import (
    _render, display_meteor_pixels, preview_composite, projected_regions, region_preview,
)
from meteorcraft_ui.application.export import DEFAULT_SETTINGS, input_snapshot
from meteorcraft_ui.backend.project import ProjectBackend

W, H = 240, 160
LENS = [-.08, .012]


def running():
    return False


def box(left, top, right, bottom):
    return [[left, top], [right, top], [right, bottom], [left, bottom]]


def photo_chart():
    return dict(kind=0, size=[W, H], center=[119.5, 79.5], scale=180., pose=np.eye(3).tolist(), distortion=LENS)


class SinglePhotoCompositeTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory(dir=Path.cwd())
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        environment = patch.dict(os.environ, METEOR_CONFIG_HOME=str(self.root / "settings"),
                                 METEOR_CACHE_ROOT=str(self.root / "cache"))
        environment.start()
        self.addCleanup(environment.stop)
        rng = np.random.default_rng(7)
        self.icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        self.base = (9000 + rng.integers(-300, 300, (H, W, 3))).astype(np.uint16)
        self.target = self.root / "base.tif"
        tifffile.imwrite(self.target, self.base, photometric="rgb", iccprofile=self.icc)
        # A warmer, brighter sky in another colour space, with three trails.
        pixels = (np.array([17000, 13000, 11000]) + rng.integers(-200, 200, (H, W, 3))).astype(np.uint16)
        for row in (40, 90, 140):
            pixels[row - 1:row + 2, 60:180] = 52000
        self.source = self.root / "frame.tif"
        tifffile.imwrite(self.source, pixels, photometric="rgb", iccprofile=imagecodecs.cms_profile("adobergb"))
        stamp = project.signature(self.target)
        chart = dict(photo_chart(), image_signature=stamp, stars=rng.uniform(5, 150, (20, 2)).tolist(),
                     verification=dict(training_stars=40, holdout_stars=11,
                                       holdout_median_px=.1, holdout_p95_px=.2))
        self.record = dict(image=str(self.target), flavor="external", size=[W, H], dependencies=[],
                           image_signature=stamp, external_chart=chart)
        self.sky = np.full((H, W), 255, np.uint8)
        self.sky[125:] = 0  # foreground
        self.camera = dict(size=[W, H], kind="rectilinear", params=[0] * 8, focal=180,
                           orientation=np.eye(3).tolist())
        self.candidates = [dict(id=f"M{n}", source=box(50, row - 7, 190, row + 8), decision="accepted")
                           for n, row in enumerate((40, 90, 140), 1)]

    def row(self, path, name="frame", candidates=None):
        chart = self.record["external_chart"]
        model = dict(chart=chart, camera=self.camera, candidates=candidates or self.candidates,
                     base_identity=base_identity(self.record, chart, [self.record["image_signature"]]))
        return dict(id=name, usage="meteor", path=str(path), binding=project.binding(path, self.target),
                    stitch_alignment=model)

    def scene(self, *rows):
        matte = target_sky.reviewed_mask(self.record, target_sky.png_bytes(self.sky))
        return dict(schema_version=1, sources=list(rows), reference=str(self.target),
                    meteorcraft_ui=dict(selected_reference=self.record, target_sky_mask=matte))

    def export(self, scene):
        work, out = self.root / "work", self.root / "out"
        work.mkdir(exist_ok=True)
        out.mkdir(exist_ok=True)
        plan = formal.plan_export(scene, work)
        folder = formal.export_pair(plan, normalize(dict(bits=16, percent=100, width=None)), out, work,
                                    lambda *_: None, running)
        result = []
        for name in ("流星透明层.tif", "流星合成图.tif"):
            with tifffile.TiffFile(folder / name) as tif:
                self.assertEqual(tif.pages[0].tags[34675].value, self.icc)  # the base's profile, not the source's
                result.append(tif.asarray())
        return result

    def regions(self, candidate):
        model = self.row(self.source)["stitch_alignment"]
        boxes, _ = projected_regions(candidate["source"], model, [W, H])
        mask = np.zeros((H, W), bool)
        for low, high in boxes:
            mask[low[1]:high[1], low[0]:high[0]] = True
        return mask

    def test_base_is_unaltered_and_preview_layer_and_export_agree(self):
        scene = self.scene(self.row(self.source))
        occluded = []
        layer, composite, _, _ = _render(scene, running, occluded=occluded)
        exported_layer, exported = self.export(scene)
        for first, second in ((layer, exported_layer), (composite, exported)):
            self.assertLessEqual(int(np.abs(first.astype(int) - second.astype(int)).max()), 1)

        alpha = exported_layer[..., 3]
        np.testing.assert_array_equal(exported[..., :3][alpha == 0], self.base[alpha == 0])
        changed = (exported[..., :3] != self.base).any(axis=2)
        allowed = np.zeros((H, W), bool)
        for candidate in self.candidates:
            allowed |= self.regions(candidate)
        self.assertFalse(changed[~(allowed & (self.sky > 0))].any())
        for candidate in self.candidates[:2]:
            self.assertGreater(int((alpha * self.regions(candidate)).max()), 3000, candidate["id"])
        self.assertEqual(occluded, ["frame · M3"])  # wholly over the foreground
        over = self.base + (exported_layer[..., :3].astype(float) - self.base) * (alpha[..., None] / 65535)
        self.assertLessEqual(float(np.abs(np.rint(over) - exported[..., :3]).max()), 1)

        # Between the trail core and the outline the source's different sky colour leaves no tint.
        ring = self.regions(self.candidates[0])
        ring[35:46] = False
        difference = np.abs(srgb_to_linear(exported[..., :3] / 65535) - srgb_to_linear(self.base / 65535))
        self.assertLessEqual(float(difference[ring].mean(axis=0).max()), .005)

        opaque = np.dstack((self.base, np.full((H, W), 65535, np.uint16)))
        np.testing.assert_array_equal(composite[alpha == 0], opaque[alpha == 0])
        expected = display_meteor_pixels(composite, self.icc, False)
        np.testing.assert_array_equal(preview_composite(scene, running), expected)
        viewport = MeteorViewportSource(scene)
        renderer = viewport.renderer(viewport.context[0], (W, H), viewport.context[2])
        _, shown = renderer.render(self.root, (0, 0, W, H), running)
        np.testing.assert_array_equal(shown, expected)

    def test_layer_only_export_writes_one_file_equal_to_the_full_exports_layer(self):
        scene = self.scene(self.row(self.source))
        full, _ = self.export(scene)
        backend = ProjectBackend(Path(__file__).resolve().parents[2])
        out = self.root / "layer only"
        out.mkdir()
        settings = dict(DEFAULT_SETTINGS, output_directory=str(out), include_base=True, layer_only_tiff=True)
        request = dict(kind="export_run", stitch_group=True, snapshot=scene, files_dir=self.root / "files",
                       export_settings=settings)
        written = []
        write = tifffile.imwrite

        def record(path, *args, **kwargs):
            written.append(Path(path).name)
            return write(path, *args, **kwargs)

        with patch.object(formal.tifffile, "imwrite", side_effect=record):
            result = backend.export._stitch_group(request, lambda *_: None, running)
        self.assertEqual(result["state"], "completed", result["message"])
        self.assertEqual([item["key"] for item in result["_files"]], ["meteors"])
        self.assertEqual(written, ["base.tif", "流星透明层.tif"])  # base.tif: the scratch input the layer is solved against
        folder = Path(result["staging_directory"])
        self.assertEqual([path.name for path in folder.iterdir()], ["流星透明层.tif"])
        np.testing.assert_array_equal(tifffile.imread(folder / "流星透明层.tif"), full)

    def test_region_preview_equals_that_window_of_the_full_preview(self):
        from meteor_align import stitch_meteor_layer as layer_module
        diagonal = [[62, 36], [68, 34], [182, 140], [176, 144]]  # crosses M1 and M2 and leaves their windows
        self.candidates = [dict(self.candidates[0]), dict(self.candidates[1]),
                           dict(id="manual:0", source=diagonal, decision="pending")]
        other = self.row(self.source, "other", [dict(id="O", source=box(50, 133, 190, 148), decision="accepted")])
        scene = self.scene(self.row(self.source), other)
        kept = self.scene(self.row(self.source, candidates=[dict(c, decision="accepted") for c in self.candidates]),
                          other)
        cache = {}
        for wanted in ("manual:0", "M1"):
            rows = scene["sources"][0]["stitch_alignment"]["candidates"]
            expected = preview_composite(
                scene if wanted == "M1" else kept, running)
            windows = []
            original = layer_module._focus_window
            with patch.object(layer_module, "_focus_window",
                              side_effect=lambda *a: windows.append((10, 20, 150, 110)) or windows[-1]):
                pixels, occluded = region_preview(scene, "frame", rows, wanted, running, cache)
            self.assertFalse(occluded)
            np.testing.assert_array_equal(pixels, expected[20:110, 10:150])
            self.assertTrue((pixels != preview_composite(self.scene(), running)[20:110, 10:150]).any())
            pixels, _ = region_preview(scene, "frame", rows, wanted, running, cache)
            left, top, right, bottom = original(rows[2 if wanted == "manual:0" else 0]["source"],
                                                scene["sources"][0]["stitch_alignment"], (W, H))
            np.testing.assert_array_equal(pixels, expected[top:bottom, left:right])
        self.assertEqual(rows[2]["decision"], "pending")  # previewing decides nothing
        self.assertEqual({key[0] for key in cache}, {"base", "sky"})

    def test_warm_up_fills_what_the_region_preview_reads(self):
        from meteor_align.stitch_meteor_layer import warm_region_preview
        row = self.row(self.source)
        scene, cache = self.scene(row), {}
        warm_region_preview(scene, running, cache)
        with patch.object(target_sky, "load_meteor_mask", side_effect=AssertionError("decoded again")):
            region_preview(scene, "frame", row["stitch_alignment"]["candidates"], "M1", running, cache)

    def test_region_preview_says_when_nothing_would_show(self):
        row = self.row(self.source)
        rows = row["stitch_alignment"]["candidates"]
        _, occluded = region_preview(self.scene(row), "frame", rows, "M3", running, {})
        self.assertTrue(occluded)
        own = self.row(self.target, "own", [dict(self.candidates[0])])
        with self.assertRaisesRegex(ValueError, "底图"):
            region_preview(self.scene(own), "own", own["stitch_alignment"]["candidates"], "M1", running, {})
        self.camera = dict(self.camera, orientation=[[-1, 0, 0], [0, 1, 0], [0, 0, -1]])
        row = self.row(self.source)
        with self.assertRaisesRegex(ValueError, "超出底图范围"):
            region_preview(self.scene(row), "frame", rows, "M1", running, {})

    def test_rejected_candidate_leaves_preview_layer_and_export(self):
        self.candidates[0]["decision"] = "rejected"
        scene = self.scene(self.row(self.source))
        layer, composite = self.export(scene)
        area = self.regions(self.candidates[0])
        self.assertFalse(layer[area].any())
        np.testing.assert_array_equal(composite[..., :3][area], self.base[area])
        np.testing.assert_array_equal(preview_composite(scene, running)[area],
                                      preview_composite(self.scene(), running)[area])

    def test_base_frame_is_not_composited_again(self):
        own = self.row(self.target, "own", [dict(self.candidates[0])])
        other = self.row(self.source)
        in_base = []
        with_own = preview_composite(self.scene(other, own), running, in_base=in_base)
        np.testing.assert_array_equal(with_own, preview_composite(self.scene(other), running))
        self.assertEqual(in_base, ["own · M1"])
        self.assertEqual(own["stitch_alignment"]["candidates"][0]["decision"], "accepted")
        plan = formal.reviewed_plan(self.scene(other, own))
        self.assertEqual(([s[0] for s in plan.sources], plan.in_base), ([str(self.source)], 1))
        self.assertEqual({row for row, _ in target_sky.review_regions(
            self.scene(other, own), None, include_clear=True)}, {"frame"})

        alone = self.scene(own)
        np.testing.assert_array_equal(preview_composite(alone, running),
                                      preview_composite(self.scene(), running))
        viewport = MeteorViewportSource(alone)
        renderer = viewport.renderer(viewport.context[0], (W, H), viewport.context[2])
        _, shown = renderer.render(self.root, (0, 0, W, H), running)
        np.testing.assert_array_equal(shown, preview_composite(self.scene(), running))
        for call in (lambda: formal.reviewed_plan(alone), lambda: _render(alone, running)):
            with self.assertRaisesRegex(ValueError, "底图"):
                call()

    def test_export_check_of_the_app_says_why_the_base_frame_is_left_out(self):
        backend = ProjectBackend(Path(__file__).resolve().parents[2])
        out = self.root / "out"
        out.mkdir()
        settings = dict(DEFAULT_SETTINGS, output_directory=str(out))
        own = self.row(self.target, "own", [dict(self.candidates[0])])
        reports = []
        for rows in ((own,), (own, self.row(self.source))):
            snapshot = input_snapshot(self.scene(*rows), self.root / "project.json", backend, "B", settings)
            request = dict(snapshot, kind="export_inspect", export_settings=settings, files_dir=self.root / "files")
            reports.append(backend.export.run(request, lambda *_: None, running)["inspection"])
        self.assertEqual([r["can_export"] for r in reports], [False, True])
        self.assertIn("没有可合成的流星", reports[0]["message"])
        self.assertIn("1 条流星已在底图中", reports[1]["message"])

    def test_base_frame_is_recognised_by_path_or_identical_content(self):
        copy, edited = self.root / "copy.tif", self.root / "edited.tif"
        shutil.copyfile(self.target, copy)
        tifffile.imwrite(edited, self.base + 1, photometric="rgb", iccprofile=self.icc)
        self.assertTrue(is_base_frame(dict(path=str(self.target)), self.record))
        self.assertTrue(is_base_frame(dict(path=str(copy)), self.record))
        self.assertTrue(is_base_frame(dict(path=str(self.source), original_path=str(copy)), self.record))
        self.assertFalse(is_base_frame(dict(path=str(edited)), self.record))
        self.assertFalse(is_base_frame(dict(path=str(self.root / "missing.tif")), self.record))

    def test_outline_beyond_the_lens_range_is_outside_not_an_error(self):
        turned = dict(self.camera, orientation=[[-1, 0, 0], [0, 1, 0], [0, 0, -1]])
        model = dict(chart=photo_chart(), camera=turned)
        self.assertEqual(projected_regions(box(50, 30, 190, 50), model, [W, H]), ([], True))
        self.camera = turned
        outside = []
        preview_composite(self.scene(self.row(self.source)), running, outside=outside)
        self.assertEqual(outside, ["frame · M1", "frame · M2", "frame · M3"])

    def test_trail_running_off_a_photo_past_its_lens_range_is_clipped_and_drawn(self):
        angle = np.deg2rad(60)  # the frame looks 60 degrees to the side; its far end is behind the base's horizon
        self.camera = dict(self.camera, focal=60, orientation=[[np.cos(angle), 0, -np.sin(angle)], [0, 1, 0],
                                                               [np.sin(angle), 0, np.cos(angle)]])
        outline = box(1, 82, 238, 98)
        model = dict(chart=photo_chart(), camera=self.camera)
        self.assertFalse(np.isfinite(forward(np.array(outline, float), model)).all())
        boxes, clipped = projected_regions(outline, model, [W, H])
        self.assertTrue(boxes and clipped)
        self.candidates = [dict(id="M1", source=outline, decision="accepted")]
        layer, composite = self.export(self.scene(self.row(self.source)))
        self.assertTrue(layer[..., 3].any())
        np.testing.assert_array_equal(composite[..., :3][layer[..., 3] == 0], self.base[layer[..., 3] == 0])

    def test_cloud_weight_and_cache_key_include_the_lens_terms(self):
        chart = photo_chart()
        chart.update(scale=120., distortion=[-.2, .05])
        points = np.array([[119.5, 79.5], [200., 30.], [10., 150.]])
        points = np.floor(points)

        def derivative(delta):
            return chart_rays(points + delta, chart) - chart_rays(points - delta, chart)

        area = np.linalg.norm(np.cross(derivative([.001, 0]), derivative([0, .001])), axis=1)
        density = cloud_occlusion._density_factor((H, W), chart)[tuple(points.astype(int).T[::-1])]
        np.testing.assert_allclose(density / density[0], area[0] / area, rtol=1e-4)
        record = dict(self.record, size=[640, 480],
                      external_chart=dict(self.record["external_chart"], size=[640, 480]))
        self.assertEqual(target_sky.cloud_key(record)[2]["distortion"], LENS)


if __name__ == "__main__":
    unittest.main()
