import os, unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5.QtCore import QCoreApplication
from PyQt5.QtWidgets import QApplication, QVBoxLayout, QWidget

from meteorcraft_ui.ui.checklist import CheckList
from meteorcraft_ui.ui.photo_card import PhotoTools


class PhotoToolsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.host = QWidget()
        layout = QVBoxLayout(self.host)
        self.rows = CheckList("photos")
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
        actions = self.tools.menu_for("a").actions()
        actions[0].trigger()
        self.tools.add.click()
        self.assertEqual(self.seen, [("remove", "meteor", "a"), ("add", "meteor", "")])
        self.tools.set_busy(True)
        enabled = [action.isEnabled() for action in self.tools.menu_for("a").actions()]
        self.assertEqual(enabled, [False, False, False, False, True])  # only the report stays readable
        self.assertEqual(len(self.tools.menu_for("").actions()), 2)


if __name__ == "__main__":
    unittest.main()
