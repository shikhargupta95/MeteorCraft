"""Project material removal and group bookkeeping never touch image files."""
import unittest

from meteor_align.groups import create_group, normalize_groups, update_group
from meteor_align.materials import remove_sources


def project():
    return dict(groups=[dict(id="g", name="rig", anchor_id="a")],
                sources=[dict(id=name, group_id="g", matrix=1, status="ok") for name in "abc"])


class MaterialTests(unittest.TestCase):
    def test_removing_the_anchor_invalidates_the_rest_of_its_group(self):
        data = project()
        remove_sources(data, ["a"])
        self.assertEqual([item["id"] for item in data["sources"]], ["b", "c"])
        self.assertTrue(all("matrix" not in item and item["status"] == "待对齐" for item in data["sources"]))
        self.assertIsNone(data["groups"][-1]["anchor_id"])

    def test_removing_another_source_keeps_alignments(self):
        data = project()
        remove_sources(data, ["c"])
        self.assertEqual([item["matrix"] for item in data["sources"]], [1, 1])

    def test_malformed_groups_are_rejected(self):
        for groups, text in (({}, "列表"), ([dict(id="")], "编号"), ([dict(id="g", name=1)], "文字")):
            with self.subTest(text), self.assertRaisesRegex(ValueError, text):
                normalize_groups(dict(groups=groups, sources=[]))
        with self.assertRaisesRegex(ValueError, "不存在"):
            normalize_groups(dict(sources=[dict(id="a", group_id="nope")]))
        with self.assertRaisesRegex(ValueError, "属于该组"):
            normalize_groups(dict(groups=[dict(id="g", anchor_id="zzz")], sources=[]))

    def test_changing_a_group_reference_invalidates_members(self):
        data = project()
        with self.assertRaisesRegex(ValueError, "组名"):
            create_group(data, "  ")
        other = create_group(data, "second")
        with self.assertRaisesRegex(ValueError, "属于该组"):
            update_group(data, other["id"], dict(name="x", camera="", lens="", position="", anchor_id="a"))
        with self.assertRaisesRegex(ValueError, "组名"):
            update_group(data, "g", dict(name=" ", camera="", lens="", position="", anchor_id="a"))
        update_group(data, "g", dict(name="rig", camera="c", lens="l", position="p", anchor_id="b"))
        self.assertEqual(data["sources"][0]["status"], "待对齐")


if __name__ == "__main__":
    unittest.main()
