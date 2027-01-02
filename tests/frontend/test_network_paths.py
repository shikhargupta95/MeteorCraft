"""A project naming another computer is not opened before the user agrees."""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZIP_STORED, ZipFile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore, QtWidgets

from meteorcraft_ui.application.project_package import _MANIFEST
from meteorcraft_ui.ui import network_paths


class NetworkPathTests(unittest.TestCase):
    def package(self, document, members=()):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        path = self.folder / "night.mcproj"
        with ZipFile(path, "w", ZIP_STORED) as archive:
            archive.writestr("manifest.json", json.dumps(_MANIFEST))
            archive.writestr("project.json", json.dumps(document))
            for name, text in members:
                archive.writestr(name, text)
        return path

    def test_hosts_are_found_in_every_place_a_path_can_hide(self):
        path = self.package(
            {"sources": [{"path": r"\\One\share\a.tif", "binding": ["x", ["//two/share/b", 1, 2]]},
                         {"path": r"\\?\UNC\three\share\c.tif"}, {"path": r"\\?\C:\d.tif"}, {"path": "files/e.tif"}, {"path": r"\\?\GLOBALROOT\Device\Mup\six\share"}]},
            [("files/job.json", json.dumps({r"\\four\share\f": 1})),
             ("files/pano.pto", 'i w1 h1 n"\\\\five\\share\\g.tif"\n')])
        self.assertEqual(network_paths.project_hosts(path), {"one", "two", "three", "four", "five", "globalroot"})

    def test_the_user_is_asked_once_per_computer_and_no_is_respected(self):
        path = self.package({"reference": r"\\nas\share\a.tif"})
        settings = QtCore.QSettings(str(self.folder / "s.ini"), QtCore.QSettings.IniFormat)
        with patch.object(network_paths, "_settings", return_value=settings), \
                patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.No) as ask:
            self.assertFalse(network_paths.may_open(None, path))
            ask.return_value = QtWidgets.QMessageBox.Yes
            self.assertTrue(network_paths.may_open(None, path))
            self.assertTrue(network_paths.may_open(None, path))
            self.assertEqual(ask.call_count, 2)

    def test_local_and_unreadable_projects_ask_nothing(self):
        path = self.package({"reference": r"C:\photos\a.tif"})
        with patch.object(QtWidgets.QMessageBox, "question") as ask:
            self.assertTrue(network_paths.may_open(None, path))
            path.write_bytes(b"broken")
            self.assertTrue(network_paths.may_open(None, path))
        ask.assert_not_called()


if __name__ == "__main__":
    unittest.main()
