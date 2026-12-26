"""The status checklist, and the stitch page's photo list built on it."""
import os
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import tifffile
from PIL import ImageCms
from PyQt5 import QtCore, QtGui, QtWidgets
from PyQt5.QtTest import QTest

from meteor_align import desktop_stitch
from meteorcraft_ui.app import ProjectController
from meteorcraft_ui.application.session import ProjectSession
from meteorcraft_ui.qt_runtime import prepare_qt
from meteorcraft_ui.ui.checklist import CheckList
from meteorcraft_ui.ui.theme import TOKENS, apply_theme
from meteorcraft_ui.ui.window import MainWindow

ROOT = Path(__file__).resolve().parents[2]
NAMES = ("east", "north", "west")


def colour(item):
    brush = item.data(QtCore.Qt.ForegroundRole)
    return None if brush is None else QtGui.QBrush(brush).color().name()


def states(widget):
    return {Path(item.text().replace("⚠ ", "")).stem: (item.checkState() == QtCore.Qt.Checked, colour(item))
            for item in map(widget.item, range(widget.count()))}


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        prepare_qt()
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        apply_theme(self.app, "dark")
        self.addCleanup(apply_theme, self.app, "dark")


class CheckListTests(Base):
    def test_rows_colours_toggle_and_busy(self):
        widget = CheckList("frames")
        self.addCleanup(widget.close)
        seen = []
        widget.toggled.connect(lambda *args: seen.append(args))
        widget.set_rows([("a", "one", True, "warning", "why"), ("b", "two", True, "ok", ""),
                         ("c", "three", False, "neutral", "")])
        widget.resize(240, widget.height())
        widget.show()
        self.app.processEvents()
        first, second, third = map(widget.item, range(3))
        self.assertEqual((first.text(), first.toolTip(), colour(first)), ("⚠ one", "why", TOKENS["st_err"]))
        self.assertEqual((colour(second), colour(third)), (TOKENS["st_ok"], None))
        self.assertEqual((first.checkState(), third.checkState()), (QtCore.Qt.Checked, QtCore.Qt.Unchecked))
        self.assertEqual(seen, [])  # filling the list is not a user toggle
        # The colour must survive the application stylesheet, not just sit in the model.
        area = widget.visualItemRect(first)
        image = widget.viewport().grab(area).toImage()
        want = QtGui.QColor(TOKENS["st_err"])
        self.assertTrue(any(sum(abs(a - b) for a, b in zip(image.pixelColor(x, y).getRgb()[:3], want.getRgb()[:3])) < 60
                            for x in range(image.width()) for y in range(image.height())))
        widget.setCurrentRow(0)
        QTest.keyClick(widget, QtCore.Qt.Key_Space)
        self.assertEqual(seen, [("a", False)])
        widget.setEnabled(False)
        QTest.keyClick(widget, QtCore.Qt.Key_Space)
        self.assertEqual(seen, [("a", False)])
        apply_theme(self.app, "light")
        self.app.processEvents()
        self.assertEqual(colour(first), TOKENS["st_err"])


class StitchPhotoListTests(Base):
    def setUp(self):
        super().setUp()
        cache = Path(os.environ.get("METEORCRAFT_TEST_CACHE_ROOT", ROOT / ".cache" / "stitch-photo-list"))
        cache.mkdir(parents=True, exist_ok=True)
        temp = tempfile.TemporaryDirectory(dir=cache)
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        isolation = patch.dict(os.environ, {"METEOR_CONFIG_HOME": str(self.folder / "config"),
                                            "METEOR_CACHE_ROOT": str(self.folder / "cache")})
        isolation.start()
        self.addCleanup(isolation.stop)
        self.profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
        paths = []
        for index, name in enumerate(NAMES):
            paths.append(self.folder / f"{name}.tif")
            tifffile.imwrite(paths[-1], np.full((64, 96, 3), 40 + index, np.uint8), photometric="rgb",
                             iccprofile=self.profile)
        self.session = ProjectSession(ROOT)
        self.session.create("frames", self.folder)
        self.addCleanup(self.session.close)
        self.window = MainWindow()
        self.controller = ProjectController(self.session, self.window)
        self.addCleanup(self.close_window)
        self.controller._refresh()
        self.window.show()
        self.controller.import_materials([str(path) for path in paths], "base")
        self.wait(lambda: self.controller._import_thread is None and not self.controller.busy)
        self.session.set_panorama_mode("surround")
        self.controller._refresh()
        self.page = self.window._panorama

    def close_window(self):
        self.wait(lambda: self.controller._preview_thread is None)
        self.controller.recovery._timer.stop()
        self.controller.reference_actions.sky_masks.stop()
        self.window.allow_close = True
        self.window.close()
        self.window.deleteLater()
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)

    def wait(self, ready):
        deadline = time.monotonic() + 60
        while not ready():
            self.assertLess(time.monotonic(), deadline)
            self.app.processEvents()
            time.sleep(.01)

    def render(self, outliers):
        def fake(paths, mode, projection, work, *args, **kwargs):
            tiff, png, pto = work / "out.tif", work / "out.png", work / "out.pto"
            tifffile.imwrite(tiff, np.full((64, 96, 4), 255, np.uint8), photometric="rgb",
                             extrasamples="unassalpha", iccprofile=self.profile)
            image = QtGui.QImage(96, 64, QtGui.QImage.Format_RGB32)
            image.fill(QtCore.Qt.blue)
            image.save(str(png))
            lines = ["p f4 w96 h64 v360"]
            lines += [f'i w96 h64 f0 v60 n"{path.as_posix()}"' for path in paths]
            lines += [f"c n{i} N{i + 1} x1 y1 X1 Y1 t0" for i in range(len(paths) - 1)]
            pto.write_text("\n".join(lines) + "\n", encoding="utf-8")
            composition = desktop_stitch._saved_composition(
                SimpleNamespace(pto=pto, wrap=False), np.array([[0, 0], [96, 64]]), [[96, 64]] * len(paths))
            return dict(source_profile_name="sRGB", alignment=pto, tiff=tiff, image=png, projection="surround",
                        composition=composition, native_size=(96, 64), used_proxy_matches=True,
                        colour_outliers=[dict(path=str(paths[i]), index=i, share=share) for i, share in outliers])

        with patch.object(desktop_stitch, "render_preview", fake):
            self.controller.stitching.start()
            self.wait(lambda: not self.controller.busy and self.controller.stitching.worker is None)

    def test_flags_persist_and_follow_the_selection(self):
        green, red = TOKENS["st_ok"], TOKENS["st_err"]
        neutral = {name: (True, None) for name in NAMES}
        self.assertEqual(states(self.page.photos), neutral)
        self.assertFalse(self.page.photos_card.isHidden())
        self.render([(1, .17)])
        flagged = {"east": (True, green), "north": (True, red), "west": (True, green)}
        self.assertEqual(states(self.page.photos), flagged)
        self.assertIn("17%", self.page.photos.item(1).toolTip())
        self.assertIn("色彩异常原片：north", self.page.hint.text())

        # Saved with the project.
        self.session.save()
        path = self.session.path
        self.session.close()
        self.controller.stitching.view_key = None
        self.session.open(path)
        self.controller._refresh()
        self.assertEqual(states(self.page.photos), flagged)
        self.assertIn("色彩异常原片：north", self.page.hint.text())

        # Unticking goes through the Materials table's request; the old verdicts no longer apply.
        requests = []
        self.window.material_enabled_requested.connect(lambda *args: requests.append(args))
        source = self.session.project["sources"][1]
        self.page.photos.item(1).setCheckState(QtCore.Qt.Unchecked)
        self.assertEqual(requests, [(source["id"], "base", False)])
        self.assertFalse(self.session.project["sources"][1]["base_enabled"])
        self.assertEqual(states(self.page.photos), dict(neutral, north=(False, None)))
        self.assertNotIn("色彩异常", self.page.hint.text())

        # A new render replaces the verdicts.
        self.render([])
        self.assertEqual(states(self.page.photos), {"east": (True, green), "north": (False, None),
                                                    "west": (True, green)})
        self.assertNotIn("色彩异常", self.page.hint.text())


if __name__ == "__main__":
    unittest.main()
