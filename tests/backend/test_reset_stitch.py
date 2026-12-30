"""Resetting a stitch rewrites the developed photos all together or not at all."""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from meteorcraft_ui.application import raw_restore


class RedevelopTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name).resolve()
        self.rows = []
        for name in ("a", "b"):
            raw = self.folder / f"{name}.NEF"
            raw.write_bytes(b"raw")
            path = raw_restore.raw_input.developed_path(raw, self.folder, False)
            path.write_bytes(b"old")
            self.rows.append(dict(id=name, path=str(path), original_path=str(raw)))
        self.rows.append(dict(id="tif", path=str(self.folder / "own.tif")))

    def redevelop(self, fail=()):
        def develop(raws, folder, progress, cancelled, shadows):
            rows = []
            for raw in raws:
                if Path(raw).stem in fail:
                    rows.append(dict(raw=raw, error="broken raw"))
                    continue
                target = raw_restore.raw_input.developed_path(raw, folder, shadows)
                target.write_bytes(b"new")
                rows.append(dict(raw=raw, path=str(target)))
            return rows

        with patch.object(raw_restore.raw_input, "develop", develop), \
                patch.object(raw_restore.raw_workspace, "fix_shadows", return_value=False):
            return raw_restore.redevelop(self.rows)

    def contents(self):
        return [Path(row["path"]).read_bytes() for row in self.rows[:2]]

    def test_rewrites_every_developed_photo(self):
        result = self.redevelop()
        self.assertEqual(result, {row["id"]: row["path"] for row in self.rows[:2]})
        self.assertEqual(self.contents(), [b"new", b"new"])
        self.assertEqual(list(self.folder.glob(".reset-*")), [])

    def test_a_deleted_developed_photo_is_written_again(self):
        Path(self.rows[0]["path"]).unlink()
        self.redevelop()
        self.assertEqual(self.contents(), [b"new", b"new"])

    def test_an_identical_result_leaves_the_file_as_it_was(self):
        Path(self.rows[0]["path"]).write_bytes(b"new")
        before = os.stat(self.rows[0]["path"])
        self.assertEqual(list(self.redevelop()), ["b"])
        after = os.stat(self.rows[0]["path"])
        self.assertEqual((after.st_mtime_ns, after.st_ino), (before.st_mtime_ns, before.st_ino))

    def test_one_failure_or_a_missing_raw_replaces_nothing(self):
        with self.assertRaisesRegex(ValueError, "broken raw"):
            self.redevelop(fail=("b",))
        self.assertEqual(self.contents(), [b"old", b"old"])
        Path(self.rows[0]["original_path"]).unlink()
        with self.assertRaises(ValueError):
            self.redevelop()
        self.assertEqual(self.contents(), [b"old", b"old"])


if __name__ == "__main__":
    unittest.main()
