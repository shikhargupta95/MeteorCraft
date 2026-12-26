"""ProjectSession refusals: no project, unknown arguments, wrong materials and damaged settings."""
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from meteorcraft_ui.application import session as module
from meteorcraft_ui.application.session import ProjectError, ProjectSession
from tests.tempcache import cache_root

ROOT = Path(__file__).resolve().parents[2]


class Base(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory(dir=cache_root())
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name).resolve()
        isolation = patch.dict(os.environ, {"METEOR_CONFIG_HOME": str(self.folder / "config"),
                                            "METEOR_CACHE_ROOT": str(self.folder / "cache")})
        isolation.start()
        self.addCleanup(isolation.stop)
        self.session = ProjectSession(ROOT)
        self.addCleanup(self.session.close)

    def refused(self, message, call, *args):
        with self.assertRaisesRegex(ProjectError, message):
            call(*args)


class ClosedSessionTests(Base):
    def test_mutations_need_an_open_project(self):
        s = self.session
        calls = [
            (s.remove_from_material_purpose, ["a"], "base"), (s.set_ha_state, {}), (s.store_camera_solution, {}),
            (s.store_stitch_preview, {}), (s.set_panorama_mode, "local"), (s.set_panorama_parameters, {}),
            (s.set_meteor_selection_parameters, "a", {}), (s.set_export_settings, {}), (s.save,),
            (s.save_as, self.folder / "x.mcproj"), (s.set_last_page, "materials"),
            (s.create_processing_request, "solve"),
        ]
        for call, *args in calls:
            with self.subTest(call=call.__name__), self.assertRaises(ProjectError):
                call(*args)
        with self.assertRaises(ProjectError):
            s.set_ha_adoption(None)

    def test_queries_answer_with_empty_results(self):
        s = self.session
        self.assertEqual(s.name, "")
        self.assertIsNone(s.recovery_retirement())
        self.assertFalse(s.meteor_status["can_detect"])
        with s.edit():
            pass
        self.assertIsNone(s.path)

    def test_unknown_arguments_are_refused_first(self):
        s = self.session
        self.refused("素材用途", s.apply_material_import, {}, "sky", None)
        self.refused("素材用途", s.set_material_enabled, "a", "sky", True)
        self.refused("素材用途", s.set_material_usage, "a", "sky")
        self.refused("素材用途", s.remove_from_material_purpose, ["a"], "sky")
        self.refused("素材分类", s.set_material_role, "a", "sky?")
        self.refused("底图模式", s.set_panorama_mode, "cube")
        self.refused("工作区页面", s.set_last_page, "nowhere")
        self.refused("请先打开或新建项目", s.set_material_enabled, "a", "base", True)

    def test_destinations_and_project_files(self):
        s = self.session
        self.refused("完整 .mcproj", module._new_destination, Path("x.mcproj"))
        self.refused("项目保存文件夹", s.create, "a", " ")
        self.refused("项目保存文件夹", s.create, "a", self.folder / "none")
        self.refused("找不到项目文件", s.open, self.folder / "none.mcproj")
        with self.assertRaisesRegex(ProjectError, "无法加载工程后端"), \
                patch.object(module, "ProjectBackend", side_effect=ImportError("x")):
            ProjectSession(ROOT)

    def test_reserved_names_and_damaged_metadata(self):
        self.assertEqual(module._material_id("CON.tif", set()), "_CON")
        self.refused("无法保存当前页面", module._write_last_page, {"meteorcraft_ui": []}, "materials")
        self.refused("素材状态格式无效", module._write_material_stale,
                     {"meteorcraft_ui": {"material_stale": []}}, {"base"})


class OpenSessionTests(Base):
    def setUp(self):
        super().setUp()
        self.session.create("guards", self.folder)
        self.paths = []
        for name in ("a", "b"):
            path = self.folder / f"{name}.tif"
            tifffile.imwrite(path, np.zeros((32, 48, 3), np.uint16), photometric="rgb")
            self.paths.append(path)
        report = self.session._backend.scan_materials([str(p) for p in self.paths])
        self.session.apply_material_import(report, "base", self.session.material_token)
        self.ids = [row["id"] for row in self.session.project["sources"]]

    def test_material_refusals_leave_the_project_unchanged(self):
        s, first = self.session, self.ids[0]
        before = s.project
        self.refused("尚未设为此用途", s.set_material_enabled, first, "meteor", True)
        self.refused("未参与当前流星处理", s.create_manual_edit, first)
        s.remove_from_material_purpose([], "base")
        self.assertFalse(s.relink_material(first, self.paths[0]))
        s.set_material_role(first, s.project["sources"][0].get("content_role", "sky"))
        self.assertEqual([r["path"] for r in s.project["sources"]], [r["path"] for r in before["sources"]])

    def test_meteor_review_is_required(self):
        s = self.session
        self.refused("请先检测", s.set_meteor_selection_parameters, self.ids[0], {})
        self.assertFalse(s.manual_selection_status(self.ids[0])["can_edit"])
        self.refused("记录无效", s.apply_manual_edit, {}, [])
        s.set_material_usage(self.ids[0], "both")
        self.refused("记录无效", s.apply_manual_edit, {"source_id": self.ids[0]}, [])

    def test_manual_selection_without_edits(self):
        s = self.session
        s.set_material_usage(self.ids[0], "meteor")
        edit = s.create_manual_edit(self.ids[0])
        self.assertEqual(tuple(edit["source_size"]), (48, 32))
        self.refused("没有可撤销", s.undo_manual_selection, self.ids[0])
        self.refused("请闭合一个新选区", s.apply_manual_edit, edit, [[], []])
        with self.assertRaises(ProjectError):
            s.set_manual_selection_parameters(self.ids[0], {"nope": object()})
        self.paths[0].write_bytes(b"gone")
        self.refused("", s.create_manual_edit, self.ids[0])

    def test_panorama_settings_validation(self):
        s = self.session
        with self.assertRaises(ProjectError):
            s.set_panorama_parameters({"projection": "cube"})
        self.assertFalse(s.set_ha_state(s.project.get("meteorcraft_ui", {}).get("ha")))
        self.assertFalse(s.set_ha_state({"x": 1}))  # no Hα layers: the roster is unchanged
        self.assertEqual(s.project["meteorcraft_ui"]["ha"], {"x": 1})

    def test_task_requests_are_validated(self):
        s = self.session
        self.refused("素材处理任务", s.create_processing_request, "nothing")
        self.refused("定位设置格式无效", s.create_processing_request, "solve", "base", [])
        with self.assertRaisesRegex(ProjectError, "底图模式"):
            s.create_processing_request("solve", mode="cube")
        self.refused("没有后台进程结果", s.collect_processing_result, {"kind": "nothing"}, {}, 0, False)
        self.refused("未知任务类型", s.apply_processing_result, {"kind": "nothing"}, {})

    def test_save_refuses_a_removed_project_and_workspace_locations(self):
        s = self.session
        s.set_last_page("panorama")
        target = self.folder / "copy.mcproj"
        s.path.unlink()
        s.set_material_enabled(self.ids[0], "base", False)
        self.refused("移走或删除", s.save)
        self.refused("无法另存工程|移走|变化", s.save_as, target)
        self.assertFalse(target.exists())
        from meteor_align import storage
        self.refused("临时工作目录之外", s.create, "x", storage.cache_dir("project-workspaces"))


if __name__ == "__main__":
    unittest.main()
