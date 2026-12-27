"""Settings validation, lease checks, cleanup safety and the software log."""
import json
import logging
import os
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from meteor_align import storage


class StorageCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name).resolve()
        self.root = self.directory / "cache"
        env = patch.dict(os.environ, {"METEOR_CACHE_ROOT": str(self.root),
                                      "METEOR_CONFIG_HOME": str(self.directory / "runtime")})
        env.start()
        self.addCleanup(env.stop)
        self.root.mkdir()

    def lease(self, **record):
        folder = storage.managed("cache") / "_active_tasks"
        folder.mkdir(exist_ok=True)
        slot = folder / ("a" * 32 + ".json")
        slot.write_text(json.dumps(dict(pid=os.getpid(), running=True, **record)), encoding="utf-8")
        return slot


class SettingsTests(StorageCase):
    def test_each_invalid_preference_is_named_and_not_saved(self):
        for key, value in (("press_loupe", 1), ("wheel_detail", "yes"), ("gpu_sky", None),
                           ("performance_mode", "turbo"), ("max_workers", 0),
                           ("diagnostic_logging", "on")):
            with self.subTest(key):
                with self.assertRaises(ValueError):
                    storage.save_config({key: value})
                self.assertEqual(storage.config()[key], storage._DEFAULT_SETTINGS[key])

    def test_settings_must_be_an_object_and_directories_are_fixed(self):
        with self.assertRaisesRegex(ValueError, "须为对象"):
            storage.save_config([])
        with self.assertRaisesRegex(ValueError, "固定存储目录"):
            storage.save_config({"cache_dir": str(self.directory / "elsewhere")})
        storage.settings_home().joinpath("storage.json").write_text("[1]", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "无法读取设置"):
            storage.config()

    def test_a_directory_in_place_of_the_settings_file_is_refused(self):
        (storage.settings_home() / "storage.json").mkdir(parents=True)
        with self.assertRaisesRegex(ValueError, "设置文件路径无效"):
            storage.config()


class ManagedFolderTests(StorageCase):
    def test_foreign_or_mislabelled_cache_folders_are_never_adopted(self):
        folder = self.root / storage.CACHE_FOLDERS["cache"]
        folder.mkdir()
        (folder / "user-photo.tif").write_bytes(b"x")
        with self.assertRaisesRegex(ValueError, "未登记文件"):
            storage.managed("cache")
        (folder / "user-photo.tif").unlink()
        marker = folder / ".meteor-managed.json"
        marker.mkdir()
        with self.assertRaisesRegex(ValueError, "标记"):
            storage.managed("cache")
        marker.rmdir()
        marker.write_text(json.dumps({"kind": "logs"}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "用途不一致"):
            storage.managed("cache")

    def test_paths_outside_the_cache_are_not_cache_files(self):
        with self.assertRaisesRegex(ValueError, "无效的后端缓存文件"):
            storage.cache_file(self.directory / "outside.json")
        (self.root / ".backend-cache.lock").mkdir()
        with self.assertRaisesRegex(ValueError, "无效的缓存锁"):
            storage.managed("cache")

    def test_workspace_paths(self):
        workspaces = self.root / storage.CACHE_FOLDERS["cache"] / "project-workspaces"
        allowed = workspaces / "key" / "files" / "a.bin"
        self.assertEqual(storage.task_data_path(allowed), allowed)
        for path in (workspaces / "key" / "other", workspaces / "key"):
            with self.assertRaisesRegex(ValueError, "工程工作目录无效"):
                storage.task_data_path(path)


class LeaseTests(StorageCase):
    def test_damaged_leases_count_as_busy_and_block_cache_accounting(self):
        slot = self.lease()
        for damaged in (dict(pid=0, running=True), dict(pid=1, running=1),
                        dict(pid=1, running=True, reservation="", bytes=1),
                        dict(pid=1, running=True, reservation="a", bytes=-1)):
            with self.subTest(damaged):
                slot.write_text(json.dumps(damaged), encoding="utf-8")
                with self.assertRaises(storage.CacheSpaceError):
                    storage._read_lease(slot)
                self.assertTrue(storage.is_busy())

    def test_reservation_pointing_outside_the_cache_is_rejected(self):
        self.lease(reservation=os.path.join("..", "..", "escape"), bytes=1)
        with self.assertRaisesRegex(storage.CacheSpaceError, "预留目录"):
            storage.storage_usage("cache")

    def test_reservations_need_a_new_directory_inside_the_cache(self):
        for attempt in (self.directory / "outside", storage.managed("cache")):
            with self.assertRaisesRegex(ValueError, "独立新目录"):
                with storage.reserve_cache(attempt, 1):
                    pass

    def test_dead_and_live_processes_are_told_apart(self):
        self.assertTrue(storage.alive(os.getpid()))
        self.assertFalse(storage.alive(2**22 + 12345))


class ManualCleanupTests(StorageCase):
    def entry(self, kind="cache", name="stars-" + "c" * 64 + ".npz", size=8):
        folder = storage.managed(kind)
        if kind == "cache":
            folder = folder / "analysis"
            folder.mkdir(exist_ok=True)
        path = folder / name
        path.write_bytes(b"x" * size)
        return path

    def test_only_recognised_files_are_planned_and_removed(self):
        known, unknown = self.entry(), self.entry(name="notes.txt")
        native = storage.managed("cache") / "projects" / ("d" * 16)
        preview = native / "preview-base" / ("e" * 64) / "ready.json"
        preview.parent.mkdir(parents=True)
        preview.write_text("{}", encoding="utf-8")
        other = preview.parent.parent / "keep.me"
        other.write_bytes(b"x")
        root, planned = storage.plan_manual_cleanup("cache")
        self.assertEqual(set(planned), {known, preview})
        count, removed, usage = storage.apply_manual_cleanup("cache", root, planned)
        self.assertEqual((count, removed), (2, 10))
        self.assertTrue(unknown.exists() and other.exists())
        self.assertFalse(usage["busy"])

    def test_logs_cleanup_accepts_only_software_logs(self):
        log = self.entry("logs", "software-20260101.log")
        foreign = self.entry("logs", "other.log")
        self.assertEqual(list(storage.plan_manual_cleanup("logs")[1]), [log])
        self.assertTrue(foreign.exists())

    def test_a_stale_or_busy_plan_is_refused(self):
        path = self.entry()
        root, planned = storage.plan_manual_cleanup("cache")
        with self.assertRaisesRegex(ValueError, "目录已变化"):
            storage.apply_manual_cleanup("cache", root / "moved", planned)
        path.write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "已变化"):
            storage.apply_manual_cleanup("cache", root, planned)
        self.lease()
        for call in (lambda: storage.plan_manual_cleanup("cache"),
                     lambda: storage.apply_manual_cleanup("cache", root, planned)):
            with self.assertRaisesRegex(ValueError, "正在运行"):
                call()
        self.assertTrue(path.exists())

    def test_removal_skips_files_that_changed_or_are_locked_and_stops_when_enough_is_freed(self):
        first, second = self.entry(), self.entry(name="stars-" + "f" * 64 + ".npz")
        planned = storage.plan_manual_cleanup("cache")[1]
        self.assertEqual(storage._remove_candidates(planned, needed=0), (0, 0))
        second.write_bytes(b"different")
        with patch.object(Path, "unlink", side_effect=PermissionError("locked")):
            self.assertEqual(storage._remove_candidates(planned), (0, 0))
        self.assertEqual(storage._remove_candidates(planned), (1, 8))
        self.assertFalse(first.exists())
        self.assertTrue(second.exists())


class PreviewWorkTests(StorageCase):
    def reserve(self, error, project, attempt=None):
        with ExitStack() as stack, patch.object(storage, "reserve_cache", side_effect=error):
            result = storage.reserve_preview_work(stack, attempt or self.root / "attempt", 1000, project)
            return result, result.parent.is_dir()

    def test_an_unreadable_cache_falls_back_beside_the_project(self):
        project = self.directory / "p.json"
        denied = PermissionError(13, "denied", str(self.root / "x"))
        for error in (storage.CacheInventoryUnavailable("unreadable"), denied):
            job, existed = self.reserve(error, project)
            self.assertEqual(job.parent.parent, self.directory)
            self.assertTrue(existed)
            self.assertFalse(job.parent.exists())
        inside, _ = self.reserve(storage.CacheInventoryUnavailable("unreadable"), self.root / "p.json")
        self.assertEqual(inside.parent.parent, storage.settings_home())

    def test_unrelated_errors_and_full_disks_are_not_hidden(self):
        with self.assertRaises(PermissionError):
            self.reserve(PermissionError(13, "denied", str(self.directory / "photo.tif")), "p.json")
        with self.assertRaises(storage.CacheInventoryUnavailable):
            self.reserve(storage.CacheInventoryUnavailable("unreadable"), None)
        with patch.object(storage.shutil, "disk_usage", return_value=type("U", (), dict(free=1))()):
            with self.assertRaisesRegex(storage.CacheSpaceError, "空间不足"):
                self.reserve(storage.CacheInventoryUnavailable("unreadable"), self.directory / "p.json")

    def test_index_writes_outside_the_cache_are_silently_skipped(self):
        outside = self.directory / "index.json"
        storage.save_cache_index(outside, {"a": 1})
        self.assertFalse(outside.exists())


class SoftwareLogTests(StorageCase):
    def test_a_log_line_does_not_walk_the_rest_of_the_cache(self):
        with patch.object(storage, "_accounted_files", side_effect=AssertionError("walked the cache")):
            storage.log_event("cheap")
        self.assertIn("cheap", storage.recent_software_log())

    def test_old_logs_make_room_for_new_lines(self):
        old = storage.managed("logs") / "software-20000101.log"
        old.write_bytes(b"x" * 2000)
        with patch.object(storage, "_budget", return_value=1000):
            storage.log_event("fits after trimming")
        self.assertFalse(old.exists())

    def test_recent_log_keeps_the_newest_whole_lines_within_the_limit(self):
        logs = storage.managed("logs")
        (logs / "software-20260101.log").write_bytes(b"old entry\n" * 10)
        (logs / "software-20260102.log").write_bytes(b"first\n" + b"y" * (512 * 1024) + b"\nlast line\n")
        (logs / "software-20260103.log").write_bytes(b"")
        text = storage.recent_software_log()
        self.assertIn("[earlier entries omitted]\nlast line", text)
        self.assertNotIn("first", text)
        self.assertNotIn("old entry", text)  # the newer file used the whole allowance
        self.assertNotIn("20260103", text)

    def test_handler_writes_records_and_never_raises(self):
        handler = storage._SoftwareLog()
        record = logging.LogRecord("app", logging.WARNING, __file__, 1, "disk %s", ("low",), None)
        handler.emit(record)
        self.assertIn("[WARNING app] disk low", storage.recent_software_log())
        with patch.object(storage, "log_event", side_effect=OSError("full")):
            handler.emit(record)
        handler._busy.on = True
        try:
            with patch.object(storage, "log_event") as write:
                handler.emit(record)
            write.assert_not_called()
        finally:
            handler._busy.on = False


if __name__ == "__main__":
    unittest.main()
