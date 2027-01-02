"""The desktop stitcher against the real Hugin tools on tiny synthetic photographs."""
import io
import json
import shutil
import sys
import unittest
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
import tifffile
from PIL import Image, ImageCms
from scipy.spatial.transform import Rotation

import pano_fixture as fx
from meteor_align import desktop_framing as framing
from meteor_align import desktop_stitch as stitch
from meteor_align import surround_framing
from meteor_align.hugin_geometry import tool
from meteor_align.preview_seams import PreviewSeams


def quiet(*_):
    pass


def never():
    return False


def missing_hugin():
    try:
        for name in ("pto_gen", "nona", "enblend", "pano_trafo"):
            tool(name)
    except ValueError:
        return True
    return False


def alpha_channel(path):
    return tifffile.imread(path)[..., 3]


class Scene:
    """One temporary directory holding photographs, and numbered empty work folders."""

    def __init__(self):
        self.temp = TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        self.count = 0

    def folder(self):
        self.count += 1
        path = self.root / f"work-{self.count}"
        path.mkdir()
        return path


@unittest.skipIf(missing_hugin(), "Hugin is not installed")
class NarrowStitch(unittest.TestCase):
    """Three overlapping views, about 100 degrees across, solved from scratch once."""

    @classmethod
    def setUpClass(cls):
        cls.scene = Scene()
        cls.addClassCleanup(cls.scene.temp.cleanup)
        cls.paths = fx.photographs(cls.scene.root)
        cls.frames, cls.messages, cls.timings = [], [], {}
        cls.seams = PreviewSeams(cls.paths)
        cls.work = cls.scene.folder()
        cls.result = stitch.render_preview(
            cls.paths, "local", "auto", cls.work, cls.messages.append, never,
            on_composition_frame=cls.frames.append, timings=cls.timings, preview_seams=cls.seams)

    def export(self, options, **keywords):
        destination = self.scene.root / f"export-{self.scene.count}.{options.get('format', 'tiff')}"
        stitch.render_export(self.paths, keywords.pop("composition", self.result["composition"]),
                             self.result["native_size"], options, self.scene.folder(), destination,
                             keywords.pop("progress", quiet), never, **keywords)
        return destination

    def test_preview_publishes_only_the_three_artifacts_and_frames_before_blending(self):
        result = self.result
        self.assertEqual(sorted(self.work.iterdir()),
                         sorted(result[key] for key in ("alignment", "tiff", "image")))
        _, crop, bounds, layers, wrap = stitch._composition_parts(result["composition"])
        width, height = crop[1] - crop[0], crop[3] - crop[2]
        self.assertEqual(tifffile.imread(result["tiff"]).shape, (height, width, 4))
        self.assertEqual(Image.open(result["image"]).size, (width, height))
        self.assertEqual(len(layers), 3)
        self.assertFalse(wrap)
        self.assertGreater(result["native_size"][0], result["native_size"][1])
        self.assertEqual(self.frames[0].shape, (height, width, 4))
        self.assertEqual(self.frames[0].dtype, np.uint8)
        self.assertGreater(self.timings["pair_matching_s"], 0)
        self.assertIn("sRGB", result["source_profile_name"])
        self.assertEqual(result["colour_outliers"], [])

    def test_preview_seams_own_every_covered_pixel(self):
        alpha = alpha_channel(self.result["tiff"])
        self.assertIsNone(self.seams.report.get("error"))
        self.assertEqual(self.seams.owners.shape, alpha.shape)
        np.testing.assert_array_equal(self.seams.owners >= 0, alpha > 0)
        self.assertEqual(set(np.unique(self.seams.owners)) - {-1}, {0, 1, 2})

    def test_saved_geometry_rebuilds_the_same_seams(self):
        seams = PreviewSeams(self.paths)
        tiff, image = stitch.rebuild_preview_seams(
            self.paths, self.result["composition"], self.scene.folder(), quiet, never, seams)
        self.assertTrue(image.is_file())
        np.testing.assert_array_equal(alpha_channel(tiff), alpha_channel(self.result["tiff"]))
        np.testing.assert_array_equal(seams.owners >= 0, self.seams.owners >= 0)
        self.assertEqual(seams.digest, self.seams.digest)

    def test_seam_rebuild_refuses_missing_owners_changed_coverage_and_changed_sources(self):
        def rebuild(composition, seams):
            stitch.rebuild_preview_seams(self.paths, composition, self.scene.folder(), quiet, never, seams)

        seams = PreviewSeams(self.paths)
        seams.collect = lambda *args: None
        with self.assertRaisesRegex(ValueError, "接缝未能保存"):
            rebuild(self.result["composition"], seams)
        moved = self.result["composition"].replace(b'"bounds":[[', b'"bounds":[[1', 1)
        with self.assertRaisesRegex(ValueError, "无法恢复原构图"):
            rebuild(moved, PreviewSeams(self.paths))
        seams = PreviewSeams(self.paths)
        seams.sources = seams.sources[::-1]
        with self.assertRaisesRegex(ValueError, "发生变化"):
            rebuild(self.result["composition"], seams)

    def test_export_sizes_follow_the_requested_format(self):
        size = stitch.export_size(self.result["native_size"], None)
        full = tifffile.imread(self.export(dict(format="tiff", bits=16)))
        self.assertEqual(full.shape[:2], size[::-1])
        self.assertEqual(full.dtype, np.uint16)
        half = self.export(dict(format="jpeg", bits=8, percent=50))
        expected = stitch.export_size(self.result["native_size"], dict(format="jpeg", bits=8, percent=50))
        self.assertEqual(Image.open(half).size, expected)
        self.assertAlmostEqual(expected[0], size[0] / 2, delta=1)

    def test_export_applies_saved_framing(self):
        raw = self.result["composition"]
        points = framing.outline(alpha_channel(self.result["tiff"]))
        spec = framing.make_spec(raw, self.result["native_size"], points,
                                 dict(framing.DEFAULT, rotation=12.))
        options = dict(format="tiff", bits=16)
        framed = tifffile.imread(self.export(options, composition=framing.pack(raw, spec)))
        plain = tifffile.imread(self.export(options))
        self.assertEqual(framed.shape, plain.shape)
        # Turning the frame changes which pixels are covered.
        self.assertGreater(((framed[..., 3] > 0) != (plain[..., 3] > 0)).mean(), .02)
        work, destination = stitch.export_requirements(framing.pack(raw, spec), self.result["native_size"])
        self.assertGreater(work, stitch.export_requirements(raw, self.result["native_size"])[0])

    def test_large_canvases_are_exported_in_partitions_with_the_same_coverage(self):
        options = dict(format="tiff", bits=16)
        whole = tifffile.imread(self.export(options))
        with patch.object(stitch, "_uses_partitioned", return_value=True):
            parts = tifffile.imread(self.export(options))
        self.assertEqual(parts.shape, whole.shape)
        # The partitioned path picks its own seams; alpha agrees away from resampled edges.
        self.assertGreater((np.asarray(parts[..., 3] > 0) == (whole[..., 3] > 0)).mean(), .99)

    def test_export_validates_inputs_and_destination(self):
        composition, native = self.result["composition"], self.result["native_size"]

        def export(paths=None, work=None, destination=None):
            stitch.render_export(paths or self.paths, composition, native, None, work or self.scene.folder(),
                                 destination or self.scene.root / "never.tif", quiet, never)

        with self.assertRaisesRegex(ValueError, "至少两张"):
            export(paths=[self.paths[0], self.paths[0]])
        with self.assertRaisesRegex(ValueError, "独立工作目录"):
            export(destination=self.paths[0])
        work = self.scene.folder()
        with self.assertRaisesRegex(ValueError, "工作目录之外"):
            export(work=work, destination=work / "inside.tif")
        with patch.object(stitch.shutil, "disk_usage", return_value=Mock(free=10)):
            with self.assertRaisesRegex(ValueError, "磁盘没有足够空间"):
                export()
        self.assertFalse((self.scene.root / "never.tif").exists())

    def test_export_is_discarded_when_a_source_changes_or_work_is_cancelled(self):
        destination = self.scene.root / "changed.tif"
        for when in ("render", "encode"):
            real, calls = stitch.signature, []

            def changing(path):
                calls.append(path)
                limit = 3 if when == "render" else 6
                return real(path) + [1] if len(calls) > limit else real(path)

            with self.subTest(when), patch.object(stitch, "signature", changing):
                with self.assertRaisesRegex(ValueError, "发生变化"):
                    stitch.render_export(self.paths, self.result["composition"], self.result["native_size"], None,
                                         self.scene.folder(), destination, quiet, never)
                self.assertFalse(destination.exists())
        with self.assertRaises(InterruptedError):
            stitch.render_export(self.paths, self.result["composition"], self.result["native_size"], None,
                                 self.scene.folder(), destination, quiet, lambda: True)

    def test_export_reports_counted_layer_progress(self):
        from meteor_align.export_progress import ExportProgress
        seen = []
        progress = ExportProgress(lambda percent, total, message: seen.append((percent, message)))
        self.export(dict(format="tiff", bits=16), progress=progress)
        self.assertTrue(any("3/3" in message for _, message in seen), seen)
        self.assertEqual([p for p, _ in seen], sorted(p for p, _ in seen))

    def test_solved_alignment_is_reused_for_other_projections(self):
        for projection, code in (("rectilinear", 0), ("stereographic", 4), ("equirectangular", 2),
                                 ("mercator", 5), ("vertical_mercator", 6)):
            with self.subTest(projection):
                messages = []
                result = stitch.render_preview(self.paths, "local", projection, self.scene.folder(),
                                               messages.append, never, alignment=self.result["alignment"])
                self.assertEqual(result["projection"], projection)
                self.assertTrue(result["composition"].split(b"\np ", 1)[1].startswith(b"f%d " % code))
                self.assertIn("复用已求解的相机姿态与镜头", messages)
                self.assertFalse(result["used_proxy_matches"])

    def test_preview_falls_back_to_hugin_assistant_when_fast_matching_fails(self):
        messages, frames = [], []
        with patch("meteor_align.panorama_matches.prepare_matches", side_effect=ValueError("no pairs")):
            result = stitch.render_preview(self.paths, "local", "auto", self.scene.folder(),
                                           messages.append, never, on_composition_frame=frames.append)
        self.assertFalse(result["used_proxy_matches"])
        self.assertIn("快速匹配未完成，正在从原片执行完整匹配", messages)
        self.assertTrue(any("匹配同名点 · 已检查" in m or "提取照片特征" in m or "优化相机姿态" in m
                            for m in messages), messages)
        self.assertTrue(frames)

    def test_framing_snapshot_failure_does_not_stop_the_preview(self):
        messages = []
        with patch.object(stitch, "_composition_frame", side_effect=ValueError("snapshot")):
            result = stitch.render_preview(self.paths, "local", "auto", self.scene.folder(),
                                           messages.append, never, on_composition_frame=lambda _: None)
        self.assertTrue(result["image"].is_file())
        self.assertIn("继续按完整相机解生成构图预览", messages)
        self.assertIn("构图快览不可用，继续生成融合预览", messages)

    def test_failed_publication_leaves_the_work_folder_empty(self):
        work = self.scene.folder()
        with patch.object(stitch, "encode_panorama", side_effect=lambda *a, **k: None):
            with self.assertRaises(FileNotFoundError):
                stitch.render_preview(self.paths, "local", "auto", work, quiet, never,
                                      alignment=self.result["alignment"])
        self.assertEqual(list(work.iterdir()), [])

    def test_premultiplied_photographs_are_straightened_for_hugin_and_left_untouched(self):
        folder = self.scene.folder()
        paths = []
        for index, source in enumerate(self.paths):
            pixels = tifffile.imread(source)
            alpha = np.full((*pixels.shape[:2], 1), 65535, np.uint16)
            tifffile.imwrite(folder / f"associated-{index}.tif", np.dstack((pixels, alpha)), photometric="rgb",
                             extrasamples="assocalpha", iccprofile=fx.SRGB)
            paths.append(folder / f"associated-{index}.tif")
        before = [path.read_bytes() for path in paths]
        result = stitch.render_preview(paths, "local", "auto", self.scene.folder(), quiet, never)
        self.assertEqual([path.read_bytes() for path in paths], before)
        self.assertGreater(stitch.composition_input_bytes(result["composition"]), 3 * 480 * 320 * 8 - 1)
        self.assertEqual(stitch.straight_input_bytes(paths), stitch.composition_input_bytes(result["composition"]))
        self.assertIn(paths[0].name.encode(), result["alignment"].read_bytes())


def ring_pto(folder, paths, yaws_pitches, hfov):
    """A solved project written by hand: known orientations, chained by one control point each."""
    project = folder / "ring.pto"
    images = [b"i w480 h320 f0 v%.1f y%.3f p%.3f r0 a0 b0 c0 d0 e0 n\"%s\""
              % (hfov, yaw, pitch, path.as_posix().encode()) for path, (yaw, pitch) in zip(paths, yaws_pitches)]
    links = [b"c n%d N%d x240 y160 X240 Y160 t0" % (i, i + 1) for i in range(len(paths) - 1)]
    project.write_bytes(b"\n".join([b"p f2 w3600 h1800 v360 n\"TIFF_m\"", *images, *links]) + b"\n")
    return project


@unittest.skipIf(missing_hugin(), "Hugin is not installed")
class SurroundingStitch(unittest.TestCase):
    """Six level views all round plus one of the zenith, with the pose given."""

    HFOV = 90.
    POSES = [(yaw, 0.) for yaw in range(0, 360, 60)] + [(0., 90.)]

    @classmethod
    def setUpClass(cls):
        cls.scene = Scene()
        cls.addClassCleanup(cls.scene.temp.cleanup)
        texture = fx.sphere_texture()
        cls.paths = []
        for index, (yaw, pitch) in enumerate(cls.POSES):
            # The fixture's camera pitches the opposite way to Hugin's.
            path = cls.scene.root / f"ring-{index}.tif"
            cls.paths.append(fx.write(path, fx.view(texture, yaw, pitch, hfov=cls.HFOV)))
        cls.alignment = ring_pto(cls.scene.root, cls.paths, cls.POSES, cls.HFOV)

    def segmentation(self, path):
        """Sky above the horizon, ground below it."""
        index = int(Path(path).stem.split("-")[1])
        pitch = self.POSES[index][1]
        focal = 240 / np.tan(np.radians(self.HFOV / 2))
        x, y = np.meshgrid(np.arange(480) - 239.5, np.arange(320) - 159.5)
        rays = np.stack((x, y, np.full_like(x, focal)), -1)
        up = rays @ Rotation.from_euler("x", pitch, degrees=True).as_matrix().T
        return (up[..., 1] < 0).astype(np.float32)

    def preview(self, mode, projection, **keywords):
        return stitch.render_preview(self.paths, mode, projection, self.scene.folder(), quiet, never,
                                     alignment=self.alignment, **keywords)

    def test_surround_centres_the_sky_and_keeps_every_photograph(self):
        with patch("meteor_align.sky_segment.segment_probability", self.segmentation):
            plain = self.preview("surround", None)
            turned = self.preview("surround", "surround", rotation=30)
        self.assertEqual(plain["projection"], "surround")
        _, crop, bounds, _, wrap = stitch._composition_parts(plain["composition"])
        self.assertEqual(crop, (0, 1600, 0, 1600))
        self.assertFalse(wrap)
        self.assertGreaterEqual(bounds[0].min(), 10)
        self.assertLessEqual(bounds[1].max(), 1590)
        self.assertNotEqual(plain["composition"], turned["composition"])
        alpha = alpha_channel(plain["tiff"])
        middle = alpha.shape[0] // 2
        self.assertGreater(alpha[middle - 2:middle + 2, middle - 2:middle + 2].min(), 0)

    def test_saved_surround_preview_rotates_with_its_composition(self):
        with patch("meteor_align.sky_segment.segment_probability", self.segmentation):
            result = self.preview("surround", None)
        source = result["tiff"].read_bytes()
        scale = surround_framing.safe_scale(alpha_channel(result["tiff"]))
        self.assertTrue(.5 < scale <= 1)
        folder = self.scene.folder()
        output, composition, native = surround_framing.rotated_preview(
            folder, source, result["composition"], result["native_size"], 40., scale)
        turned = alpha_channel(output)
        self.assertEqual(turned.shape, alpha_channel(result["tiff"]).shape)
        _, _, bounds, _, _ = stitch._composition_parts(composition)
        ys, xs = np.nonzero(turned)
        self.assertEqual(bounds.tolist(), [[xs.min(), ys.min()], [xs.max(), ys.max()]])
        self.assertEqual(native, tuple(round(n / scale) for n in result["native_size"]))
        self.assertNotEqual(composition, result["composition"])
        with self.assertRaisesRegex(ValueError, "方形底图"):
            surround_framing.safe_scale(np.zeros((10, 10)))
        level = self.preview("local", "equirectangular")
        with self.assertRaisesRegex(ValueError, "小星球"):
            surround_framing.rotated_preview(self.scene.folder(), level["tiff"].read_bytes(),
                                             level["composition"], level["native_size"], 10., 1.)

    def test_surround_explains_a_missing_model_or_unusable_coverage(self):
        with patch("meteor_align.sky_segment.segment_probability", return_value=None):
            with self.assertRaisesRegex(ValueError, "天空模型"):
                self.preview("surround", None)
        with patch("meteor_align.sky_segment.segment_probability",
                   return_value=np.ones((320, 480), np.float32)):
            with self.assertRaisesRegex(ValueError, "构图方向"):
                self.preview("surround", None)

    def test_full_turn_local_views_wrap_in_each_periodic_projection(self):
        for projection in ("equirectangular", "cylindrical", "mercator", "auto", "stereographic"):
            with self.subTest(projection):
                if projection == "cylindrical":
                    # The zenith photograph holds a pole, which a cylinder cannot show.
                    with self.assertRaisesRegex(ValueError, "极点"):
                        self.preview("local", projection)
                    continue
                if projection == "stereographic":
                    with self.assertRaisesRegex(ValueError, "奇点"):
                        self.preview("local", projection)
                    continue
                result = self.preview("local", projection)
                _, crop, _, _, wrap = stitch._composition_parts(result["composition"])
                if projection in ("equirectangular", "mercator"):
                    self.assertTrue(wrap)
                    self.assertEqual(crop[0], 0)
                if projection == "mercator":
                    self.assertIn("墨卡托取景", stitch.mercator_notice(result["composition"]))

    def test_rectilinear_cannot_hold_a_full_turn(self):
        with self.assertRaisesRegex(ValueError, "投影"):
            self.preview("local", "rectilinear")


class PreviewArguments(unittest.TestCase):
    def test_bad_requests_are_rejected_before_any_work(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, second = (fx.write(root / name, np.zeros((8, 8, 3), np.uint16)) for name in ("a.tif", "b.tif"))
            work = root / "work"
            work.mkdir()
            for paths, mode, projection, text in (
                    ([first], "local", None, "至少两张"),
                    ([first, second], "planet", None, "未知"),
                    ([first, second], "surround", "mercator", "天顶居中"),
                    ([first, second], "local", "fisheye", "不支持")):
                with self.subTest(mode=mode, projection=projection), self.assertRaisesRegex(ValueError, text):
                    stitch.render_preview(paths, mode, projection, work, quiet, never)
            (work / "leftover").touch()
            with self.assertRaisesRegex(ValueError, "空的独立工作目录"):
                stitch.render_preview([first, second], "local", None, work, quiet, never)

    def test_photographs_need_a_shared_usable_profile(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pixels = np.zeros((8, 8, 3), np.uint16)
            bare = fx.write(root / "bare.tif", pixels, profile=None)
            broken = fx.write(root / "broken.tif", pixels, profile=b"not a profile")
            plain = fx.write(root / "plain.tif", pixels)
            lab = fx.write(root / "xyz.tif", pixels,
                           profile=ImageCms.ImageCmsProfile(ImageCms.createProfile("XYZ")).tobytes())
            with self.assertRaisesRegex(ValueError, "缺少嵌入"):
                stitch._input_details([bare])
            with self.assertRaisesRegex(ValueError, "无法使用"):
                stitch._input_details([broken])
            with self.assertRaisesRegex(ValueError, "不一致|无法使用"):
                stitch._input_details([plain, lab])
            sizes, profile = stitch._input_details([plain, plain])
            self.assertEqual(sizes.tolist(), [[8, 8], [8, 8]])
            self.assertEqual(profile, fx.SRGB)


class CompositionData(unittest.TestCase):
    INFO = b'# meteorcraft-render {"bounds":[[0,0],[99,49]],"layers":[[60,50]],"wrap":false}\n'
    PTO = b"p f2 w100 h50 v100\ni f0\n"

    def test_parses_crop_bounds_layers_and_wrap(self):
        _, crop, bounds, layers, wrap = stitch._composition_parts(self.PTO + self.INFO)
        self.assertEqual(crop, (0, 100, 0, 50))
        self.assertEqual(bounds.tolist(), [[0, 0], [99, 49]])
        self.assertEqual(layers, [[60, 50]])
        self.assertFalse(wrap)

    def test_damaged_composition_is_rejected(self):
        for name, broken in (
                ("type", "text"),
                ("no details", self.PTO),
                ("two charts", self.PTO + self.PTO + self.INFO),
                ("crop", self.PTO.replace(b"v100", b"v100 S0,200,0,50") + self.INFO),
                ("bounds", self.PTO + self.INFO.replace(b"[[0,0],[99,49]]", b"[[0,0,0],[1,1,1]]")),
                ("layer count", self.PTO + self.INFO.replace(b"[[60,50]]", b"[]")),
                ("layer size", self.PTO + self.INFO.replace(b"[[60,50]]", b"[[600,50]]")),
                ("wrap", self.PTO + self.INFO.replace(b"false", b"0"))):
            with self.subTest(name), self.assertRaisesRegex(ValueError, "构图数据无效"):
                stitch._composition_parts(broken)

    def test_export_size_uses_width_or_percent_and_keeps_aspect(self):
        self.assertEqual(stitch.export_size((400, 200), dict(format="tiff", percent=50)), (200, 100))
        self.assertEqual(stitch.export_size((400, 200), dict(format="tiff", width=100)), (100, 50))
        with self.assertRaisesRegex(ValueError, "推荐尺寸无效"):
            stitch.export_size((1, 200))

    def test_requirements_reject_impossible_canvases_and_grow_for_partitions(self):
        with self.assertRaisesRegex(ValueError, "65500"):
            stitch.export_requirements(self.PTO + self.INFO, (70000, 35000), dict(format="jpeg", bits=8))
        wrapped = self.PTO + self.INFO.replace(b"false", b"true")
        with self.assertRaisesRegex(ValueError, "像素上限"):
            stitch.export_requirements(wrapped, (65537, 33000), dict(format="tiff", bits=16))
        small = stitch.export_requirements(self.PTO + self.INFO, (100, 50))
        with patch.object(stitch, "_uses_partitioned", return_value=True):
            self.assertGreater(stitch.export_requirements(self.PTO + self.INFO, (100, 50))[0], small[0])

    def test_mercator_notice_names_the_trimmed_edges(self):
        def notice(numbers):
            return stitch.mercator_notice(b"p\n" + stitch._MERCATOR_LIMITS + numbers + b"\n")

        self.assertIn("顶部", notice(b"-30 80 -30 70"))
        self.assertIn("底部", notice(b"-80 30 -70 30"))
        self.assertEqual(notice(b"-30 30 -30 30"), "")
        self.assertEqual(notice(b"-30 30 -40 30"), "")
        self.assertEqual(notice(b"nonsense"), "")
        self.assertEqual(stitch.mercator_notice(None), "")
        self.assertEqual(stitch.mercator_notice(b"p f5\n"), "")

    def test_field_and_radius_are_inverse_for_every_projection(self):
        for projection in (0, 2, 4, 6):
            field = stitch._field_from_radius(projection, stitch._field_radius(projection, 40.))
            self.assertAlmostEqual(field, 80., places=9)

    def test_mercator_limits_only_cut_what_cannot_be_drawn(self):
        self.assertEqual(stitch._mercator_limits(100., -20., 30., ()), (-20., 30.))
        bottom, top = stitch._mercator_limits(360., 10., 90., (0,))
        self.assertEqual(bottom, 10.)
        self.assertLess(top, 90.)


class AlignmentValidation(unittest.TestCase):
    def test_project_must_list_and_connect_every_photograph(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            paths = [root / "a.tif", root / "b.tif", root / "c.tif"]
            pto = root / "p.pto"

            def check(names, links):
                rows = [b'i w1 n"%s"' % name for name in names]
                rows += [b"c n%d N%d x0 y0 X0 Y0 t%d" % link for link in links]
                pto.write_bytes(b"\n".join(rows))
                stitch._validate_alignment(pto, paths)

            names = [b"a.tif", b"b.tif", b"c.tif"]
            check(names, [(0, 1, 0), (1, 2, 0)])
            with self.assertRaisesRegex(ValueError, "张数"):
                check(names[:2], [])
            with self.assertRaisesRegex(ValueError, "无法对应"):
                check([b"a.tif", b"c.tif", b"b.tif"], [])
            with self.assertRaisesRegex(ValueError, "c.tif"):
                check(names, [(0, 1, 0), (1, 2, 1)])


class NativeProcess(unittest.TestCase):
    """The process wrapper, with Python standing in for a Hugin executable."""

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        patcher = patch.object(stitch, "tool", return_value=sys.executable)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_failure_reports_exit_code_and_last_log_lines(self):
        native = stitch._Native(self.folder, never)
        with self.assertRaisesRegex(ValueError, "3.*two three four"):
            native.run("stage", "fake", "-c",
                       "import sys;print('one\\ntwo\\nthree\\nfour',file=sys.stderr);sys.exit(3)")

    def test_cancellation_stops_a_running_tool_and_its_children(self):
        polls = []

        def cancelled():
            polls.append(1)
            return len(polls) > 3

        native = stitch._Native(self.folder, cancelled)
        started = stitch.monotonic()
        with self.assertRaises(InterruptedError):
            native.run("stage", "fake", "-c",
                       "import subprocess,sys;subprocess.run([sys.executable,'-c','import time;time.sleep(30)'])")
        self.assertLess(stitch.monotonic() - started, 20)

    def test_progress_receives_whole_lines_while_the_tool_runs(self):
        blocks = []
        stitch._Native(self.folder, never).run(
            "stage", "fake", "-c", "import time,sys;print('line 1',flush=True);time.sleep(.8)",
            progress=blocks.append, omp_threads=1)
        self.assertEqual(b"".join(blocks).split(), [b"line", b"1"])

    def test_work_space_budget_is_enforced(self):
        (self.folder / "large.bin").write_bytes(b"x" * 100)
        stitch._Native(self.folder, never, budget=100).check_space()
        with self.assertRaisesRegex(ValueError, "工作空间"):
            stitch._Native(self.folder, never, budget=100).check_space(extra=1)

    def test_transform_rejects_a_short_answer(self):
        native = stitch._Native(self.folder, never)
        with patch.object(native, "run", return_value=b"1 2\n"):
            with self.assertRaisesRegex(ValueError, "数量"):
                native.transform(self.folder / "p.pto", [(0, 1, 1), (0, 2, 2)])


if __name__ == "__main__":
    unittest.main()
