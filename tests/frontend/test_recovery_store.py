"""Recovery slots refuse damaged, foreign and already-used records."""

import errno
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from meteorcraft_ui.application import recovery
from meteorcraft_ui.application.project_lock import ProjectInUseError
from meteorcraft_ui.application.recovery import RecoveryStore, project_signature
from meteorcraft_ui.application.session import ProjectSession
from tests.tempcache import cache_root


class RecoveryStoreTests(unittest.TestCase):
    def setUp(self):
        repository = Path(__file__).resolve().parents[2]
        fixture = TemporaryDirectory(prefix="recovery-store-", dir=cache_root())
        self.addCleanup(fixture.cleanup)
        self.folder = Path(fixture.name)
        env = patch.dict(os.environ, {"METEOR_CONFIG_HOME": str(self.folder / "runtime"),
                                      "METEOR_CACHE_ROOT": str(self.folder / "caches")})
        env.start()
        self.addCleanup(env.stop)
        self.store = RecoveryStore(repository)
        self.session = ProjectSession(repository)
        self.addCleanup(self.session.close)

    def snapshot(self):
        self.session.create("slots", self.folder)
        self.session.set_panorama_mode("surround")
        return self.session.capture_recovery_snapshot()

    def written(self):
        snapshot = self.snapshot()
        saved = self.store.write(snapshot)
        path, record = next((path, row) for path, row, _ in self.store._slots() if row)
        return snapshot, saved, path, record

    def test_process_identity_is_only_reported_for_live_processes(self):
        self.assertIsInstance(recovery._process_created(os.getpid()), int)
        self.assertIsNone(recovery._process_created(0xFFFFFFF0))

    def test_a_file_cannot_stand_in_for_the_recovery_folder(self):
        path = self.folder / "plain"
        path.write_bytes(b"")
        with self.assertRaises(ValueError):
            recovery._plain(path, directory=True)

    @unittest.skipUnless(os.name == "nt", "msvcrt lock")
    def test_a_busy_lock_is_retried_and_other_failures_are_reported(self):
        self.store.root.parent.mkdir(parents=True, exist_ok=True)
        with patch("msvcrt.locking", side_effect=[OSError(errno.EACCES, "busy"), None]) as locking:
            with self.store._locked():
                pass
        self.assertEqual(locking.call_count, 2)
        with patch("msvcrt.locking", side_effect=OSError(errno.EIO, "disk")):
            with self.assertRaises(ValueError):
                with self.store._locked():
                    pass

    def test_a_swapped_lock_file_is_rejected(self):
        self.store.root.parent.mkdir(parents=True, exist_ok=True)
        other = self.folder.stat()
        with patch.object(recovery.os, "fstat", return_value=other):
            with self.assertRaises(ValueError):
                with self.store._locked():
                    pass

    def test_tampered_records_fail_validation(self):
        record = self.written()[3]
        self.store._validate(record)
        changes = (
            {"version": 2}, {"scope": "other"}, {"document": {"schema_version": 2, "sources": []}},
            {"document": None}, {"id": "short"}, {"revision": 0}, {"pid": 0}, {"retired": "no"},
            {"source_path": "relative.mcproj"}, {"updated_at": None}, {"baseline": record["baseline"][:4]},
            {"baseline": [*record["baseline"][:4], "digest"]}, {"revision": record["revision"] + 1},
        )
        for change in changes:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.store._validate({**record, **change})

    def test_a_damaged_slot_is_listed_as_unrestorable(self):
        _, _, path, _ = self.written()
        path.write_text("{broken", encoding="utf-8")
        row, = self.store.list_snapshots()
        self.assertEqual((row["id"], row["name"], row["can_restore"]), ("", path.name, False))

    def test_writes_from_a_stale_or_forged_capture_are_refused(self):
        snapshot = self.snapshot()
        with self.assertRaises(ValueError):
            self.store.write({**snapshot, "_fence": None})
        with self.assertRaises(ValueError):
            self.store.write({**snapshot, "source_path": str(self.folder / "elsewhere.mcproj")})
        with self.assertRaises(ValueError):
            self.store.write({**snapshot, "baseline": [0, 0, 0, 0, "0" * 64]})
        self.assertEqual(self.store.list_snapshots(), [])

    def test_nothing_is_overwritten_when_no_slot_can_be_verified(self):
        snapshot = self.snapshot()
        self.store.root.mkdir(parents=True, exist_ok=True)
        for index in range(3):
            (self.store.root / f"snapshot-slot-mcproj-{index}.json").write_text("{}", encoding="utf-8")
        with self.assertRaises(ValueError):
            self.store.write(snapshot)
        self.assertEqual({path.read_text() for path in self.store.root.glob("*.json")}, {"{}"})

    def test_a_failed_package_write_leaves_no_payload(self):
        snapshot = self.snapshot()
        with patch.object(recovery, "write_package", side_effect=OSError("full")):
            with self.assertRaises(OSError):
                self.store.write(snapshot)
        self.assertEqual(list(self.store.root.glob("snapshot-*.mcproj")), [])

    def test_a_newer_revision_replaces_the_previous_payload(self):
        _, first, path, record = self.written()
        self.session.set_last_page("meteors")
        second = self.store.write(self.session.capture_recovery_snapshot())
        self.assertNotEqual(first["id"], second["id"])
        self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["id"], second["id"])
        self.assertFalse(self.store._payload(record).exists())

    def test_owner_is_judged_by_process_identity_then_project_lock(self):
        record = self.written()[3]
        self.store._alive = lambda pid: False
        self.assertEqual(self.store._owner(record), "available")
        self.store._alive = lambda pid: True
        self.assertEqual(self.store._owner(record), "running")
        self.assertEqual(self.store._owner({**record, "owner_created": record["owner_created"] + 1}), "available")
        legacy = {**record, "owner_created": None}
        self.assertEqual(self.store._owner({**legacy, "source_path": str(self.folder / "gone" / "a.mcproj")}),
                         "unknown")
        for error in (ProjectInUseError("held"), OSError("denied")):
            with patch.object(recovery, "ProjectLock", side_effect=error):
                self.assertEqual(self.store._owner(legacy), "unknown")
        with patch.object(recovery, "ProjectLock") as lock:
            self.assertEqual(self.store._owner(legacy), "available")
        lock.return_value.close.assert_called_once_with()

    def test_listing_hides_running_sessions_and_blocks_unknown_ones(self):
        saved = self.written()[1]
        for owner, expected in (("running", []), ("unknown", [False]), ("available", [True])):
            with patch.object(self.store, "_owner", return_value=owner):
                self.assertEqual([row["can_restore"] for row in self.store.list_snapshots()], expected)
        with patch.object(self.store, "_owner", return_value="running"):
            with self.assertRaises(ValueError):
                self.store.get(saved["id"])

    def test_get_rejects_bad_ids_and_unrestorable_snapshots(self):
        _, saved, _, record = self.written()
        for snapshot_id in (None, "../x", "0" * 32):
            with self.subTest(snapshot_id=snapshot_id), self.assertRaises(ValueError):
                self.store.get(snapshot_id)
        with patch.object(self.store, "_owner", return_value="available"):
            self.assertEqual(self.store.get(saved["id"]), record)
            self.store._payload(record).unlink()
            self.assertFalse(self.store.list_snapshots()[0]["can_restore"])
            with self.assertRaises(ValueError):
                self.store.get(saved["id"])

    def test_a_moved_project_can_still_be_restored_as_a_copy(self):
        record = self.written()[3]
        row = self.store._describe({**record, "source_path": str(self.folder / "moved.mcproj")})
        self.assertTrue(row["can_restore"])
        self.assertNotEqual(row["message"], self.store._describe(record)["message"])

    def test_saved_and_restored_markers_require_matching_files(self):
        source = self.folder / "done.mcproj"
        source.write_bytes(b"content")
        signature = project_signature(source)
        self.assertTrue(self.store._already_saved({"source_path": str(source), "save_signature": signature}))
        self.assertFalse(self.store._already_saved({"source_path": str(source)}))
        self.assertFalse(self.store._already_saved({"source_path": str(source) + "x", "save_signature": signature}))
        self.assertTrue(self.store._already_restored({"restore_intent": {"path": str(source), "signature": signature}}))
        for intent in (None, {"path": 1}, {"path": "relative.mcproj"}, {"path": str(source) + "x"}):
            with self.subTest(intent=intent):
                self.assertFalse(self.store._already_restored({"restore_intent": intent}))

    def test_retiring_requires_the_capturing_session(self):
        snapshot = self.snapshot()
        fence = snapshot["_fence"]
        self.assertIsNone(self.store.retire(None))
        with self.assertRaises(ValueError):
            self.store.retire({"_fence": fence, "session_id": "other", "source_path": fence.source_path})
        self.store.retire({"_fence": fence, "session_id": fence.session_id, "source_path": fence.source_path})
        self.assertTrue(fence.retired)
        self.assertIsNone(self.store.write(snapshot))

    def test_saving_without_recovery_data_still_retires_the_epoch(self):
        fence = self.snapshot()["_fence"]
        with self.store.saving(fence) as publish:
            self.assertIsNone(publish(self.folder / "staged"))
        self.assertTrue(fence.retired)

    def test_restore_rejects_a_record_or_package_that_changed(self):
        record = self.written()[3]
        target = self.folder / "restored.mcproj"
        with patch.object(self.store, "_owner", return_value="available"):
            with self.assertRaises(ValueError):
                with self.store.restore({**record, "revision": 99}, target, self.folder / "files"):
                    self.fail("changed record was accepted")
            with patch.object(recovery, "read_document", return_value={}):
                with self.assertRaises(ValueError):
                    with self.store.restore(record, target, self.folder / "files"):
                        self.fail("mismatched package was accepted")

    def test_missing_or_malformed_inputs_block_restoring(self):
        (self.folder / "sky.tif").write_bytes(b"x")
        source = {"path": "sky.tif", "original_path": None}
        self.assertEqual(recovery._missing_sources({"sources": [source]}, self.folder), "")
        self.assertEqual(recovery._missing_sources(
            {"reference": "files/ref.tif", "sources": [{"path": "files/a.tif"}]}, self.folder), "")
        for document in ({"reference": "gone.tif", "sources": []},
                         {"sources": [{"path": "sky.tif", "original_path": "gone.tif"}]},
                         {"sources": [{"path": ""}]}, {"sources": [None]}, {}):
            with self.subTest(document=document):
                self.assertTrue(recovery._missing_sources(document, self.folder))

    def test_dependency_paths_are_anchored_without_touching_the_original(self):
        document = {"reference": "ref.tif", "reference_astrometry": "none", "sources": [{
            "path": "a.tif", "calibration": {"anchor_signature": ["b.tif", 1, 2]},
            "calibration_sky_region": {"source_signature": ["c.tif", 1, 2]},
            "binding": ["id", ["d.tif", 1, 2], None], "last_export": {"output": "e.tif"},
        }], "meteorcraft_ui": {"meteor_review": {"frames": {"a": {"astrometry": {"origin": "f.json"}}, "b": 1}}}}
        resolved = recovery.resolve_input_paths(document, self.folder)
        source = resolved["sources"][0]
        anchored = lambda name: str(self.folder / name)
        self.assertEqual(resolved["reference"], anchored("ref.tif"))
        self.assertEqual(source["calibration"]["anchor_signature"][0], anchored("b.tif"))
        self.assertEqual(source["calibration_sky_region"]["source_signature"][0], anchored("c.tif"))
        self.assertEqual(source["binding"][1][0], anchored("d.tif"))
        self.assertEqual(source["last_export"]["output"], anchored("e.tif"))
        self.assertEqual(resolved["meteorcraft_ui"]["meteor_review"]["frames"]["a"]["astrometry"]["origin"],
                         anchored("f.json"))
        self.assertEqual(document["reference"], "ref.tif")


if __name__ == "__main__":
    unittest.main()
