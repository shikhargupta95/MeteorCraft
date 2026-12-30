"""Folder and file names outside every ANSI code page, against the real Hugin tools."""
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import tifffile

import pano_fixture as fx
from meteor_align import desktop_stitch as stitch
from meteor_align import tool_codepage
from meteor_align.hugin_geometry import tool
from meteor_align.preview_seams import PreviewSeams

STAR = "\U0001F320"  # in no Windows ANSI code page, so this means the same on every locale


def quiet(*_):
    pass


def never():
    return False


def names(pto):
    content = Path(pto).read_bytes()
    return [stitch._pto_image_path(Path(pto), match) for match in stitch._PTO_IMAGE.finditer(content)]


def with_names_in(composition, encoding):
    return stitch._PTO_IMAGE.sub(lambda m: m[1] + m[2].decode("utf8").encode(encoding) + m[3], composition)


@unittest.skipUnless(sys.platform == "win32" and tool_codepage.UPSTREAM.is_dir(), "needs the bundled Hugin")
class AnyLanguagePaths(unittest.TestCase):
    """Photographs, work folders and the export all lie in folders named in several scripts."""

    @classmethod
    def setUpClass(cls):
        tool_codepage.prepare()
        cls.temp = TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.root = Path(cls.temp.name).resolve() / f"{STAR} फोटो 流星 Фото José"
        photos = cls.root / f"photos {STAR}"
        photos.mkdir(parents=True)
        texture = fx.sphere_texture()
        cls.paths = [fx.write(photos / f"é {STAR} 流星-{i}.tif", fx.view(texture, yaw))
                     for i, yaw in enumerate((-22., 0., 22.))]
        cls.count = 0
        cls.seams = PreviewSeams(cls.paths)
        cls.result = stitch.render_preview(cls.paths, "local", "auto", cls.folder(), quiet, never,
                                           on_composition_frame=quiet, preview_seams=cls.seams)

    @classmethod
    def folder(cls):
        cls.count += 1
        path = cls.root / f"cache {STAR}" / f"work-{cls.count}"
        path.mkdir(parents=True)
        return path

    def rebuild(self, paths, composition):
        seams = PreviewSeams(paths)
        tiff, _ = stitch.rebuild_preview_seams(paths, composition, self.folder(), quiet, never, seams)
        np.testing.assert_array_equal(seams.owners >= 0, tifffile.imread(tiff)[..., 3] > 0)
        return seams

    def test_preview_keeps_the_real_names_in_the_saved_project(self):
        self.assertIsNone(self.seams.report.get("error"))
        self.assertEqual(names(self.result["alignment"]), self.paths)

    def test_reopening_rebuilds_the_seams_and_reuses_the_alignment(self):
        self.assertEqual(self.rebuild(self.paths, self.result["composition"]).digest, self.seams.digest)
        again = stitch.render_preview(self.paths, "local", "cylindrical", self.folder(), quiet, never,
                                      alignment=self.result["alignment"])
        self.assertEqual(names(again["alignment"]), self.paths)

    def test_the_hugin_assistant_fallback(self):
        with patch("meteor_align.panorama_matches.prepare_matches", return_value=None):
            result = stitch.render_preview(self.paths, "local", "auto", self.folder(), quiet, never)
        self.assertEqual(names(result["alignment"]), self.paths)

    def test_export_into_a_named_folder(self):
        destination = self.root / f"export {STAR}" / f"全景 {STAR}.tif"
        destination.parent.mkdir()
        stitch.render_export(self.paths, self.result["composition"], self.result["native_size"],
                             dict(format="tiff", bits=16), self.folder(), destination, quiet, never)
        self.assertGreater(tifffile.imread(destination)[..., 3].max(), 0)

    def test_a_project_saved_with_ansi_names_still_opens(self):
        try:
            "José é".encode("mbcs", "strict")
        except UnicodeError:
            self.skipTest("this code page has no é")
        photos = self.root.parent / "José"
        photos.mkdir()
        paths = [fx.write(photos / f"é-{i}.tif", tifffile.imread(path)) for i, path in enumerate(self.paths)]
        result = stitch.render_preview(paths, "local", "auto", self.folder(), quiet, never)
        composition = with_names_in(result["composition"], "mbcs")
        old = self.folder() / "old.pto"
        old.write_bytes(with_names_in(result["alignment"].read_bytes(), "mbcs"))
        saved = old.read_bytes()
        self.rebuild(paths, composition)  # compares the saved bytes, so they must not be rewritten
        again = stitch.render_preview(paths, "local", "cylindrical", self.folder(), quiet, never, alignment=old)
        self.assertEqual(names(again["alignment"]), paths)
        self.assertEqual(old.read_bytes(), saved)


@unittest.skipUnless(sys.platform == "win32" and tool_codepage.UPSTREAM.is_dir(), "needs the bundled Hugin")
class ToolCodePage(unittest.TestCase):
    def test_only_the_copy_is_patched(self):
        tool_codepage.prepare()
        self.assertEqual(Path(tool("nona")).parent, tool_codepage.PATCHED)
        self.assertEqual(tool_codepage.tool_encoding(tool("nona")), "utf-8")
        self.assertEqual(tool_codepage.tool_encoding(tool_codepage.UPSTREAM / "nona.exe"), "mbcs")
        with TemporaryDirectory() as folder:
            copy = Path(folder) / "nona.exe"
            copy.write_bytes((tool_codepage.PATCHED / "nona.exe").read_bytes())
            tool_codepage.add_utf8(copy)  # already there: unchanged
            self.assertEqual(copy.read_bytes(), (tool_codepage.PATCHED / "nona.exe").read_bytes())


class ReadableProjects(unittest.TestCase):
    """A tool gets a recoded copy only when the project's names are not in the encoding it reads."""

    def check(self, stored, encoding, recoded):
        with TemporaryDirectory() as folder:
            folder = Path(folder).resolve()
            project = folder / "a.pto"
            project.write_bytes(b'i w4 n"' + "é.tif".encode(stored) + b'"\ni w4 n"b.tif"\n')
            before = project.read_bytes()
            with stitch._readable_projects(folder, ["-o", folder / "out.pto", project], encoding) as args:
                self.assertEqual(args[-1] != project, recoded)
                if recoded:
                    self.assertEqual([m[2].decode(encoding) for m in stitch._PTO_IMAGE.finditer(args[-1].read_bytes())],
                                     [(folder / "é.tif").as_posix(), (folder / "b.tif").as_posix()])
            self.assertEqual(project.read_bytes(), before)
            self.assertEqual(list(folder.iterdir()), [project])

    @unittest.skipUnless(sys.platform == "win32" and "é".encode("mbcs", "replace") == b"\xe9", "needs code page 1252")
    def test_recodes_in_either_direction(self):
        self.check("mbcs", "utf-8", True)
        self.check("utf-8", "utf-8", False)
        self.check("utf-8", "mbcs", True)
        self.check("mbcs", "mbcs", False)


if __name__ == "__main__":
    unittest.main()
