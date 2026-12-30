"""The raw working folder: remembered, validated, and measured."""

import os
import shutil
import unittest
from collections import namedtuple
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from meteor_align import raw_workspace

Usage = namedtuple("Usage", "total used free")


class RawWorkspaceTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        environment = patch.dict(os.environ, METEOR_CONFIG_HOME=str(self.root / "settings"),
                                 METEOR_CACHE_ROOT=str(self.root / "cache"))
        environment.start()
        self.addCleanup(environment.stop)
        self.folder = self.root / "照片 photos"
        self.folder.mkdir()

    def test_choice_is_remembered_and_leaves_no_probe_behind(self):
        self.assertIsNone(raw_workspace.working_folder())
        self.assertTrue(raw_workspace.first_start())
        raw_workspace.set_working_folder(str(self.folder))
        self.assertEqual(raw_workspace.working_folder(), self.folder)
        self.assertFalse(raw_workspace.first_start())
        self.assertEqual(list(self.folder.iterdir()), [])

    def test_missing_folder_or_drive_keeps_the_saved_choice(self):
        raw_workspace.set_working_folder(self.folder)
        shutil.rmtree(self.folder)
        self.assertIsNone(raw_workspace.working_folder())
        self.assertEqual(raw_workspace.saved_folder(), self.folder)
        self.assertFalse(self.folder.exists())
        with patch.object(os.path, "isdir", return_value=False):
            self.assertIsNone(raw_workspace.working_folder())
        self.folder.mkdir()
        self.assertEqual(raw_workspace.working_folder(), self.folder)

    def test_unusable_folders_are_refused_and_not_saved(self):
        file = self.root / "file"
        file.write_bytes(b"x")
        cache = self.root / "cache" / "backend"
        cache.mkdir(parents=True)
        for path in ("relative", self.root / "absent", file, cache, self.root / "cache"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                raw_workspace.set_working_folder(path)
        with patch.object(Path, "open", side_effect=PermissionError), self.assertRaisesRegex(ValueError, "无法"):
            raw_workspace.set_working_folder(self.folder)
        self.assertIsNone(raw_workspace.saved_folder())

    def test_unreadable_record_counts_as_never_chosen(self):
        record = self.root / "settings" / "raw-folder.json"
        record.parent.mkdir()
        for text in ("{", "[]", '{"folder": 3}'):
            record.write_text(text, encoding="utf-8")
            self.assertIsNone(raw_workspace.working_folder())

    def test_postpone_survives_choosing_later(self):
        raw_workspace.postpone()
        self.assertFalse(raw_workspace.first_start())
        self.assertIsNone(raw_workspace.saved_folder())
        raw_workspace.set_working_folder(self.folder)
        self.assertEqual(raw_workspace.working_folder(), self.folder)

    def install(self, *parts):
        path = self.root.joinpath(*parts, "Adobe DNG Converter.exe")
        path.parent.mkdir(parents=True)
        path.write_bytes(b"MZ")
        return path

    def test_converter_is_the_chosen_one_else_the_standard_install(self):
        with patch.dict(os.environ, ProgramFiles=str(self.root / "Programs")):
            self.assertIsNone(raw_workspace.adobe_converter())  # not installed
            self.assertTrue(raw_workspace.adobe_enabled())
            standard = self.install("Programs", "Adobe", "Adobe DNG Converter")
            self.assertEqual(raw_workspace.adobe_converter(), standard)
            chosen = self.install("my tools")
            raw_workspace.set_adobe_converter(True, chosen)
            self.assertEqual(raw_workspace.adobe_converter(), chosen)
            raw_workspace.set_adobe_converter(False)
            self.assertIsNone(raw_workspace.adobe_converter())
            self.assertFalse(raw_workspace.adobe_enabled())
            raw_workspace.set_adobe_converter(True)
            self.assertEqual(raw_workspace.adobe_converter(), chosen)  # kept while LibRaw only
            chosen.unlink()
            self.assertEqual(raw_workspace.adobe_converter(), standard)
        self.assertTrue(raw_workspace.first_start())  # not a folder choice

    def test_no_other_executable_is_accepted_from_settings(self):
        other = self.root / "other.exe"
        other.write_bytes(b"MZ")
        for path in (other, self.root / "Adobe DNG Converter.exe", Path("Adobe DNG Converter.exe")):
            with self.subTest(path=path), self.assertRaisesRegex(ValueError, "Adobe DNG Converter.exe"):
                raw_workspace.set_adobe_converter(True, path)
        with patch.dict(os.environ, ProgramFiles=str(self.root)):
            raw_workspace._write(adobe_path=str(other))  # an edited record
            self.assertIsNone(raw_workspace.adobe_converter())

    def test_space_report_keeps_the_reserve_free(self):
        reserve = raw_workspace.RESERVE
        with patch.object(shutil, "disk_usage", return_value=Usage(0, 0, 1000 + reserve)) as usage:
            report = raw_workspace.space_report(1000, self.folder / "not yet")
            self.assertFalse(raw_workspace.space_report(1001, self.folder)["enough"])
        self.assertEqual(report, dict(required=1000, free=1000 + reserve, reserve=reserve, enough=True))
        self.assertEqual(usage.call_args_list[0].args, (self.folder,))  # measured on the existing parent

    def test_unreadable_drive_has_no_room(self):
        with patch.object(shutil, "disk_usage", side_effect=OSError):
            self.assertIsNone(raw_workspace.free_bytes(self.folder))
            self.assertFalse(raw_workspace.space_report(1, self.folder)["enough"])

    def test_used_bytes_counts_nested_files(self):
        (self.folder / "a").write_bytes(b"123")
        (self.folder / "sub").mkdir()
        (self.folder / "sub" / "b").write_bytes(b"45")
        self.assertEqual(raw_workspace.used_bytes(self.folder), 5)


if __name__ == "__main__":
    unittest.main()
