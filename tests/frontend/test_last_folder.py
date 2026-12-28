"""The last project folder and the last source-photo folder are remembered separately."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from meteorcraft_ui.ui.last_folder import PROJECT, SOURCE, remember, start_folder


class LastFolderTests(unittest.TestCase):
    def test_folders_are_remembered_per_kind_and_survive_a_new_settings_object(self):
        with TemporaryDirectory() as home, TemporaryDirectory() as proj, TemporaryDirectory() as src:
            with patch.dict(os.environ, {"METEOR_CONFIG_HOME": home}):
                self.assertEqual(start_folder(SOURCE, "fallback"), "fallback")
                remember(PROJECT, Path(proj) / "a.mcproj")
                remember(SOURCE, src)
                self.assertEqual(start_folder(PROJECT), proj)
                self.assertEqual(start_folder(SOURCE), src)

    def test_a_deleted_folder_and_an_empty_choice_fall_back(self):
        with TemporaryDirectory() as home, TemporaryDirectory() as gone:
            with patch.dict(os.environ, {"METEOR_CONFIG_HOME": home}):
                remember(SOURCE, gone)
                remember(SOURCE, "")
                self.assertEqual(start_folder(SOURCE, "x"), gone)
            Path(gone).rmdir()
            with patch.dict(os.environ, {"METEOR_CONFIG_HOME": home}):
                self.assertEqual(start_folder(SOURCE, "fallback"), "fallback")


if __name__ == "__main__":
    unittest.main()
