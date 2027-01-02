"""A Hugin tool is never picked up from the current folder."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from meteor_align import hugin_geometry


class ToolLookupTests(unittest.TestCase):
    def test_current_folder_and_relative_entries_are_ignored(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "planted.exe").write_bytes(b"")
            (root / "bin").mkdir()
            (root / "bin" / "planted.exe").write_bytes(b"")
            before = os.getcwd()
            self.addCleanup(os.chdir, before)
            os.chdir(root)
            with patch.dict(os.environ, {"PATH": os.pathsep.join((".", "", "bin"))}):
                with self.assertRaises(ValueError):
                    hugin_geometry.tool("planted")
            with patch.dict(os.environ, {"PATH": str(root / "bin")}):
                self.assertEqual(Path(hugin_geometry.tool("planted")), root / "bin" / "planted.exe")
                (root / "bin" / "bare").write_bytes(b"")
                self.assertEqual(Path(hugin_geometry.tool("bare")), root / "bin" / "bare")
            os.chdir(before)


if __name__ == "__main__":
    unittest.main()
