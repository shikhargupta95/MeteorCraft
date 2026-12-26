"""Delivery file names follow the interface language; checkers accept either language."""
from contextlib import contextmanager
import json
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import tifffile

from meteor_align import export_checkpoint, export_names, formal_meteor_export as formal, ha_image, stitch_meteor_layer
from meteor_align.i18n import LANGUAGES, _catalog
from meteorcraft_ui.backend import ha_output
from meteorcraft_ui.backend.relative_tools import RelativeBackend

TABLES = (export_names.FORMAL, export_names.CELESTIAL, export_names.PAIR, export_names.HA,
          export_names.RELATIVE, export_names.FOLDERS)
# Written by 1.2; hard-coded on purpose so the table cannot drift away from them.
OLD_FORMAL = ("01_全景底图.tif", "02_流星合并透明层.tif", "03_完整合成图.tif")
OLD_LAYER = ("流星合并层_天球校准.tif", "流星合并层_天球校准_mask.tif")
EN_FORMAL = ("01_base.tif", "02_meteor_layer.tif", "03_composite.tif")
EN_LAYER = ("meteor_layer_celestial.tif", "meteor_layer_celestial_mask.tif")


def lang(code):
    return patch.dict(os.environ, METEOR_LANG=code)


class NameTableTests(unittest.TestCase):
    def test_every_name_has_a_safe_unique_english_form(self):
        for table in TABLES:
            english = [_catalog("en").get(text) for text in table.values()]
            self.assertNotIn(None, english, table)
            for name in english:
                self.assertRegex(name, r"^[\x20-\x7e]+$")
                self.assertIsNone(re.search(r'[<>:"/\\|?*]', re.sub(r"\{index:04d\}", "", name)), name)
            self.assertEqual(len({name.lower() for name in english}), len(english), table)

    def test_names_follow_language(self):
        with lang("zh"):
            self.assertEqual(tuple(export_names.localized(export_names.FORMAL).values()), OLD_FORMAL)
            self.assertEqual(tuple(export_names.localized(export_names.CELESTIAL).values()), OLD_LAYER)
        with lang("en"):
            self.assertEqual(tuple(export_names.localized(export_names.FORMAL).values()), EN_FORMAL)
            self.assertEqual(tuple(export_names.localized(export_names.CELESTIAL).values()), EN_LAYER)

    def test_match_accepts_one_whole_language_only(self):
        for code in LANGUAGES:
            with lang(code):
                for names, language in ((OLD_FORMAL, "zh"), (EN_FORMAL, "en")):
                    self.assertEqual(export_names.match(export_names.FORMAL, set(names))["base"], names[0], language)
        for bad in ({*OLD_FORMAL[:2], EN_FORMAL[2]}, set(OLD_FORMAL[:2]), {*OLD_FORMAL, *EN_FORMAL}):
            self.assertIsNone(export_names.match(export_names.FORMAL, bad), bad)


class PublicationNameTests(unittest.TestCase):
    """An export started in one language is checked correctly in the other."""

    def check(self, names, *, layer_only=False, publish):
        with TemporaryDirectory() as folder:
            parent = Path(folder).resolve()
            owner = parent / "owner"
            ready = parent / ".meteorcraft-incomplete-abcdefgh" / "ready"
            owner.mkdir()
            ready.mkdir(parents=True)
            for name in names:
                (ready / name).write_bytes(b"x")
            job = dict(route="B", external_reference=True, meteor_layer_only=layer_only, parent=str(parent),
                       parent_identity=export_checkpoint._identity(parent))
            target = parent / "MeteorCraft_20260101_000000_abcdefgh"
            files = [dict(filename=name, signature=export_checkpoint.signature(ready / name)) for name in names]
            export_checkpoint.record_publication(owner, job, ready, target, files)
            if publish:
                ready.rename(target)
            export_checkpoint._check_publication(owner, job)

    def test_old_and_english_names_are_recognised_in_both_languages(self):
        for code in LANGUAGES:
            for names, layer_only in ((OLD_FORMAL, False), (EN_FORMAL, False), (OLD_LAYER, True), (EN_LAYER, True)):
                with lang(code), self.subTest(code=code, names=names):
                    self.check(names, layer_only=layer_only, publish=False)  # staged: may resume
                    with self.assertRaisesRegex(ValueError, "已发布成品|published"):
                        self.check(names, layer_only=layer_only, publish=True)

    def test_mixed_language_files_are_rejected(self):
        with self.assertRaises(ValueError):
            self.check((*OLD_FORMAL[:2], EN_FORMAL[2]), publish=False)


class WriterNameTests(unittest.TestCase):
    def test_pair_picks_the_base_only_file_by_role(self):
        icc_base = np.full((15, 32, 4), 12000, np.uint16)
        cases = (("zh", True, {"流星透明层.tif", "流星合成图.tif", "全景底图.tif"}),
                 ("en", True, {"meteor_layer.tif", "composite.tif", "base.tif"}),
                 ("en", False, {"meteor_layer.tif", "composite.tif"}))
        for code, include_base, expected in cases:
            with lang(code), TemporaryDirectory() as folder, self.subTest(code=code, include_base=include_base):
                root = Path(folder)
                stage = root / "stage"
                stage.mkdir()
                from PIL import ImageCms
                icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
                tifffile.imwrite(root / "base.tif", icc_base, photometric="rgb", extrasamples="unassalpha",
                                 compression="lzw", rowsperstrip=4, iccprofile=icc)
                seen = []
                real = formal._segments

                def segments(*args):
                    seen.append((args[3], args[9]))  # layer, base_only
                    return real(*args)

                with patch.object(formal, "_signals", lambda *args: {}), patch.object(formal, "_segments", segments):
                    formal.write_pair(root / "base.tif", formal.PairPlan(b"", (32, 15), {}, [], [], []),
                                      {"percent": 100}, root, stage, lambda *args: None, lambda: False,
                                      include_base=include_base)
                self.assertEqual({p.name for p in stage.iterdir()}, expected)
                self.assertEqual(seen, [(True, False), (False, False), (False, True)][:len(expected)])

    def test_sample_export_names(self):
        pixels = np.zeros((4, 4, 4), np.uint16)
        for code, prefix, expected in (("zh", "流星小样-", {"流星透明层.tif", "流星合成图.tif"}),
                                       ("en", "meteor_sample-", {"meteor_layer.tif", "composite.tif"})):
            with lang(code), TemporaryDirectory() as folder, self.subTest(code=code):
                with patch.object(stitch_meteor_layer, "_render", lambda *a: (pixels, pixels, {}, [])):
                    result = stitch_meteor_layer.export({}, folder)
                self.assertTrue(result.name.startswith(prefix), result.name)
                self.assertEqual({p.name for p in result.iterdir()}, expected)

    def test_formal_pair_folder_prefix(self):
        @contextmanager
        def workspace(destination, *args, **kwargs):
            (destination.parent / "stage").mkdir()
            yield destination.parent, destination.parent / "stage"

        plan = formal.PairPlan(b"", (8, 8), {}, [], [], [])
        options = dict(format="tiff", bits=16, color="source")
        for code, prefix in (("zh", "流星双图-"), ("en", "meteor_pair-")):
            with lang(code), TemporaryDirectory() as folder, self.subTest(code=code):
                with patch.object(formal, "workspace", workspace), patch.object(formal, "write_pair"), \
                        patch.object(formal, "requirements", lambda *a: (0, 0)):
                    result = formal.export_pair(plan, options, folder, None, lambda *a: None, lambda: False,
                                                rendered_base=Path(folder) / "base")
                self.assertTrue(result.name.startswith(prefix), result.name)

    def test_aligned_hydrogen_alpha_suffixes(self):
        layer = dict(path="photo.tif", mode="identity")
        for code, monochrome, expected in (("zh", False, "photo_Ha_对齐.tif"), ("zh", True, "photo_Ha_单通道.tif"),
                                           ("en", False, "photo_Ha_aligned.tif"), ("en", True, "photo_Ha_mono.tif")):
            with lang(code), TemporaryDirectory() as folder, self.subTest(code=code, monochrome=monochrome):
                with patch.object(ha_output, "check_source"), \
                        patch.object(ha_image, "export_aligned", lambda base, source, model, out, **kw: out):
                    rows = ha_output.export_layers("base.tif", [layer], Path(folder), lambda: False,
                                                   lambda text: None, monochrome=monochrome)
                self.assertEqual(Path(rows[0]["output"]).name, expected)

    def test_relative_layer_names(self):
        def write(*paths):
            for path in paths:
                Path(path).write_bytes(b"x")
            return {"sources": []}

        item = dict(id="a", path="a.tif", matrix=np.eye(3), polygons=[], feather_px=0, expansion_px=0)
        for code, expected in (("zh", {"素材-0001_RGBA.tif", "素材-0001_mask.tif", "相对叠加_RGBA.tif", "相对叠加_mask.tif"}),
                               ("en", {"source-0001_RGBA.tif", "source-0001_mask.tif",
                                       "relative_overlay_RGBA.tif", "relative_overlay_mask.tif"})):
            with lang(code), TemporaryDirectory() as folder, self.subTest(code=code):
                core = MagicMock()
                core.export_region.side_effect = lambda *a, **k: write(a[5], a[6])
                core.export_merged.side_effect = lambda rows, size, rgba, mask, *a: write(rgba, mask)
                backend = RelativeBackend(MagicMock())
                backend.core, backend.project = core, MagicMock()
                backend.project.save_project.side_effect = lambda path, data: Path(path).write_text(json.dumps(data))
                with patch("meteorcraft_ui.backend.relative_tools.check_dependencies"), \
                        patch.object(RelativeBackend, "_check_coverage"):
                    target = backend.export(((8, 8), [], [(item, "inside", None)]), folder, "both", False,
                                            lambda: None, lambda: False)
                self.assertEqual({p.name for p in target.iterdir()}, expected | {"result.json"})
                report = json.loads((target / "result.json").read_text())
                self.assertEqual({report["layers"][0][k] for k in ("rgba", "mask")}
                                 | {report["merged"][k] for k in ("rgba", "mask")}, expected)


if __name__ == "__main__":
    unittest.main()
