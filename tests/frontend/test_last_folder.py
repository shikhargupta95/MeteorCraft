"""The last project folder and the last source-photo folder are remembered separately."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PyQt5 import QtWidgets
from PyQt5.QtTest import QTest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from meteorcraft_ui.app import ProjectController
from meteorcraft_ui.application.session import ProjectSession
from meteorcraft_ui.ui.last_folder import PROJECT, SOURCE, remember, start_folder
from meteorcraft_ui.ui.window import MainWindow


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


class SaveAsRemembersFolderTests(unittest.TestCase):
    def test_save_as_and_the_first_save_remember_the_new_folder(self):
        with TemporaryDirectory() as home, TemporaryDirectory() as first, TemporaryDirectory() as other:
            with patch.dict(os.environ, {"METEOR_CONFIG_HOME": home, "METEOR_CACHE_ROOT": home}):
                app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
                window = MainWindow()
                session = ProjectSession(Path(__file__).resolve().parents[2])
                controller = ProjectController(session, window)
                try:
                    for action, name in ((controller.choose_save_as, "copy"), (controller.save, "renamed")):
                        session.create("p-" + name, first)
                        remember(PROJECT, first)
                        controller._first_save = session.path
                        target = str(Path(other) / (name + ".mcproj"))
                        with patch.object(QtWidgets.QFileDialog, "getSaveFileName", return_value=(target, "")):
                            action()
                        for _ in range(500):
                            if not controller.busy:
                                break
                            QTest.qWait(10)
                        self.assertEqual(session.path, Path(target).resolve())
                        self.assertEqual(start_folder(PROJECT), str(Path(target).parent))
                finally:
                    session.close()
                    window.allow_close = True
                    window.close()


if __name__ == "__main__":
    unittest.main()
