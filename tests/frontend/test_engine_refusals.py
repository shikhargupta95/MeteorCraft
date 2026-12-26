"""Task records, project packages, panorama publishing and material helpers refuse bad input."""

import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import ZIP_DEFLATED, ZipFile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np

from meteorcraft_ui.application import preparation, project_package
from meteorcraft_ui.application.tasks import TaskStore
from meteorcraft_ui.backend import preparation as engine
from meteorcraft_ui.stitch_export import StitchExportWorker
from meteorcraft_ui.ui import ha_thumbnails
from tests.tempcache import cache_root


class EngineRefusalTests(unittest.TestCase):
    def setUp(self):
        fixture = TemporaryDirectory(dir=cache_root())
        self.addCleanup(fixture.cleanup)
        self.folder = Path(fixture.name).resolve()

    def test_task_records_reject_unknown_input_and_skip_damaged_files(self):
        store = TaskStore(self.folder)
        for kind, extra in (("fly", {}), ("solve", {"resumed_from": "x"})):
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                store.begin(kind, **extra)
        with self.assertRaises(ValueError):
            store.get("../escape")
        store.progress("0" * 32, 1, 2, "ignored")
        store.finish("0" * 32, {})
        task = store.begin("solve")
        (store._directory() / ("f" * 32 + ".json")).write_text("{}", encoding="utf-8")
        self.assertEqual([row["id"] for row in store.records()], [task])
        for output in ("elsewhere", "solve-" + "0" * 32, str(self.folder / ("solve-" + "0" * 32))):
            with self.subTest(output=output):
                self.assertEqual(store._normal_output(output, "solve"), "")
        store.finish(task, {"state": "nonsense", "restored_index": 2})
        row = store.get(task)
        self.assertEqual((row["state"], row["restored_index"]), ("failed", 2))

    def package(self, members, compression=0):
        path = self.folder / "bad.mcproj"
        with ZipFile(path, "w", compression) as archive:
            for name, data in members:
                archive.writestr(name, data)
        return path

    def test_damaged_or_unexpected_packages_are_refused(self):
        manifest = ('{"format": %s, "format_version": 1, "app_version": "1"}'
                    % project_package._json_bytes(project_package._MANIFEST["format"]).decode())
        good = [("manifest.json", manifest), ("project.json", "{}")]
        self.assertEqual(project_package.read_document(self.package(good)), {})
        cases = (
            [("manifest.json", manifest), ("project.json", "[]")],
            [("manifest.json", "{}"), ("project.json", "{}")],
            [("manifest.json", manifest)],
            good + [("notes.txt", "x")],
            good + [("files", "x")],
            good + [("files/a", "x"), ("files/A", "x")],
            good + [("files/con", "x")],
            good + [("manifest.json/", "")],
        )
        for members in cases:
            with self.subTest(names=[name for name, _ in members]), self.assertRaises(ValueError):
                project_package.read_document(self.package(members))
        with self.assertRaises(ValueError):
            project_package.read_document(self.package(good, ZIP_DEFLATED))
        with self.assertRaises(ValueError):
            project_package.read_document(self.folder / "old.json")
        occupied = self.folder / "work"
        occupied.mkdir()
        (occupied / "left").write_bytes(b"")
        with self.assertRaises(ValueError):
            project_package.read_package(self.package(good), occupied)
        missing = [("manifest.json", manifest), ("project.json", '{"reference": "files/gone.tif"}')]
        with self.assertRaises(ValueError):
            project_package.read_package(self.package(missing), self.folder / "empty")

    def test_choosing_a_sky_role_keeps_an_excluded_edge(self):
        source = {"path": "a.tif", "classification_suggestion": {
            "sky_edge_exclusion_suggested": True, "image_signature": [1]}}
        key = "sky_edge_exclusion_required"
        self.assertTrue(preparation.role_changes(source, "sky", lambda path: [1])[key])
        self.assertNotIn(key, preparation.role_changes(source, "sky", lambda path: [2]))

        def unreadable(path):
            raise OSError("gone")

        self.assertNotIn(key, preparation.role_changes(source, "sky", unreadable))
        self.assertTrue(preparation.role_changes({"path": "a"}, "mixed", unreadable)[key])
        self.assertFalse(preparation.role_changes({key: True}, "ground", unreadable)[key])
        backend = SimpleNamespace(enabled=lambda row, purpose: True)
        project = {"sources": [{"id": "a", "path": "a.tif"}]}
        self.assertNotEqual(preparation.preparation_inputs_digest(project, backend),
                            preparation.preparation_inputs_digest({"sources": []}, backend))
        self.assertTrue(preparation.preparation_inputs_digest(project, backend, legacy=True))

    def test_panorama_export_reports_why_it_could_not_publish(self):
        existing = self.folder / "done.tif"
        existing.write_bytes(b"keep")
        for destination, signatures in ((self.folder / "no" / "a.tif", []), (existing, []),
                                        (self.folder / "new.tif", ["stale"])):
            worker = StitchExportWorker([], signatures, None, (10, 10), {}, destination, None)
            with self.subTest(destination=destination.name):
                worker.run()
                self.assertTrue(worker.error)
                self.assertFalse(worker.published)
        self.assertEqual(existing.read_bytes(), b"keep")

    def test_task_artifacts_must_stay_inside_their_folder(self):
        root = self.folder / "jobs"
        root.mkdir()
        (root / "a.json").write_text("[]", encoding="utf-8")
        self.assertEqual(engine._contained_path(root, "a.json"), root / "a.json")
        for value, directory in (("..", True), ("a.json", True), ("sub/../a.json", False)):
            with self.subTest(value=value), self.assertRaises((ValueError, OSError)):
                engine._contained_path(root, value, directory=directory)
        with self.assertRaises(ValueError):
            engine._json(root / "a.json")
        with self.assertRaises(ValueError):
            engine._plain_path(root / "sub" / ".." / "a.json")
        self.assertFalse(engine.inputs_current({str(root / "gone"): (1,)}))

    def test_material_tasks_end_as_failed_or_cancelled(self):
        backend = engine.PreparationBackend.__new__(engine.PreparationBackend)
        request = {"kind": "settings", "settings": {}, "snapshot": {"sources": []}}
        self.assertEqual(backend.run({**request, "kind": "paint"}, None, None)["state"], "failed")
        self.assertEqual(backend.run(request, None, lambda: True)["state"], "cancelled")
        with patch.object(backend, "_settings", side_effect=ValueError("坏设置")):
            result = backend.run(request, None, lambda: False)
        self.assertEqual((result["state"], result["message"]), ("failed", "坏设置"))

    def test_thumbnail_emphasis_copes_with_thin_or_uncovered_scans(self):
        flat = np.zeros((1, 8), np.float32)
        self.assertEqual(ha_thumbnails._noise_level(flat[:, :1], flat[:, :1] == 0), .5)
        self.assertEqual(ha_thumbnails._noise_level(flat.T, flat.T == 0), .5)
        self.assertFalse(ha_thumbnails._emission(flat, flat).any())
        gray = np.arange(16, dtype=np.float32).reshape(4, 4)
        few = np.zeros((4, 4), bool)
        few[0] = True
        self.assertEqual(float(np.median(ha_thumbnails._sky_residual(gray, few)[few])), 0.0)


if __name__ == "__main__":
    unittest.main()
