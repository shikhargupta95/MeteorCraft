import os, unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtCore import QCoreApplication
from PyQt5.QtWidgets import QApplication, QVBoxLayout, QWidget

from meteorcraft_ui.ui.checklist import CheckList, PhotoTree
from meteorcraft_ui.ui.photo_card import PhotoTools


class PhotoToolsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.host = QWidget()
        layout = QVBoxLayout(self.host)
        self.rows = CheckList("photos", selectable=True)
        layout.addWidget(self.rows)
        self.tools = PhotoTools(layout, self.rows, "meteor", "add")
        self.seen = []
        self.tools.action.connect(lambda *args: self.seen.append(args))

    def test_counts_830_rows_once_and_tracks_ticks(self):
        rows = [(f"id{i}", f"DSC_{i}.tif", i % 2 == 0, "neutral", "") for i in range(830)]
        calls = []
        self.tools.recount = lambda real=self.tools.recount: (calls.append(1), real())
        self.tools._timer.timeout.disconnect()
        self.tools._timer.timeout.connect(self.tools.recount)
        self.rows.set_rows(rows)
        QCoreApplication.processEvents()
        self.assertEqual(len(calls), 1)
        self.assertIn("830", self.tools.count.text())
        self.assertIn("415", self.tools.count.text())

    def test_row_menu_names_the_photo_and_busy_blocks_changes(self):
        self.rows.set_rows([("a", "a.tif", True, "neutral", "")])
        actions = self.tools.menu_for(["a"]).actions()
        actions[0].trigger()
        self.tools.add.click()
        self.assertEqual(self.seen, [("remove", "meteor", ["a"]), ("add", "meteor", [])])
        self.tools.set_busy(True)
        enabled = [action.isEnabled() for action in self.tools.menu_for(["a"]).actions()]
        self.assertEqual(enabled, [False, False, False, False, True])  # only the report stays readable
        self.assertEqual(len(self.tools.menu_for([]).actions()), 2)

    def test_selected_rows_are_removed_together_and_ticks_stay(self):
        self.rows.set_rows([(key, key, key != "b", "neutral", "") for key in "abc"])
        self.tools.remove_selected()
        self.assertEqual(self.seen, [])
        self.tools.recount()
        self.tools.select_all.click()
        self.rows.item(0).setSelected(False)
        self.tools.recount()
        self.assertIn("已选择 2", self.tools.count.text())
        self.tools.remove.click()
        self.assertEqual(self.seen, [("remove", "meteor", ["b", "c"])])
        self.assertEqual(self.rows.states(), {"a": True, "b": False, "c": True})
        self.tools.set_busy(True)
        self.tools.remove_selected()
        self.assertEqual(len(self.seen), 1)


class PhotoTreeTests(unittest.TestCase):
    setUpClass = PhotoToolsTests.__dict__["setUpClass"]

    def setUp(self):
        self.tree = PhotoTree("photos")
        self.folders = {"a": "D:\\one\\sky", "b": "D:\\two\\sky", "c": "D:\\one\\sky"}
        self.show_rows()

    def show_rows(self, ticked="abc", keys="abc"):
        self.tree.set_rows([(key, key, key in ticked, "neutral", "") for key in keys], self.folders)

    def test_folders_with_one_name_are_told_apart_and_counted(self):
        self.assertEqual([self.tree.topLevelItem(i).text(0) for i in range(2)],
                         ["D:\\one\\sky (2)", "D:\\two\\sky (1)"])
        self.assertEqual((self.tree.count(), list(self.tree.states())), (3, ["a", "c", "b"]))

    def test_folder_selection_and_ticks_apply_to_its_photos(self):
        first, second = self.tree.topLevelItem(0), self.tree.topLevelItem(1)
        first.setSelected(True)
        self.assertEqual(self.tree.selected_keys(), ["a", "c"])
        first.child(0).setSelected(False)  # one photo less: the folder is no longer selected, the rest is
        self.assertEqual((self.tree.selected_keys(), first.isSelected()), (["c"], False))
        first.setSelected(True)
        first.setSelected(False)
        self.assertEqual(self.tree.selected_keys(), [])
        first.setSelected(True)
        self.tree.setCurrentItem(first.child(1))  # a plain click on one photo of a selected folder
        self.assertEqual(self.tree.selected_keys(), ["c"])
        seen, folder_seen = [], []
        self.tree.toggled.connect(lambda *args: seen.append(args))
        self.tree.folder_toggled.connect(lambda *args: folder_seen.append(args))
        second.child(0).setCheckState(0, 0)
        first.setCheckState(0, 0)
        self.assertEqual((seen, folder_seen), ([("b", False)], [(["a", "c"], False)]))

    def test_refresh_keeps_collapsed_folders_and_selection(self):
        self.tree.topLevelItem(1).setExpanded(False)
        self.tree.topLevelItem(0).child(0).setSelected(True)
        self.show_rows(ticked="a")
        self.assertEqual(self.tree.selected_keys(), ["a"])
        self.assertEqual(self.tree.topLevelItem(0).checkState(0), 1)  # partly ticked
        self.show_rows(keys="ab")
        self.assertFalse(self.tree.topLevelItem(1).isExpanded())


if __name__ == "__main__":
    unittest.main()
