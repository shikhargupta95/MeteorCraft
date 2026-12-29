"""The efficiency-core offer appears once, only after a crash, and applies the choice at once."""
import os
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt5 import QtCore, QtWidgets

from meteor_align import cores, storage
from meteorcraft_ui import core_offer, diagnostics

Box = QtWidgets.QMessageBox


class CoreOfferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        environment = {"METEOR_CONFIG_HOME": temp.name + "/config", "METEOR_CACHE_ROOT": temp.name + "/cache"}
        for target in (patch.dict(os.environ, environment), patch.object(cores, "layout", return_value=(1, 2)),
                       patch.object(cores, "fallbacks", 0), patch.object(diagnostics, "native_crash_last_run", False),
                       patch.object(cores, "pin_app")):
            target.start()
            self.addCleanup(target.stop)
        self.owner = QtCore.QObject()
        self.owner.window, self.owner.busy, self.owner.tasks = None, False, SimpleNamespace(running=False)

    def offer(self, answer=Box.Yes):
        offer = core_offer.CoreOffer(self.owner)
        with patch.object(Box, "question", return_value=answer) as question:
            offer._tick()
            offer._tick() if offer._timer.isActive() else None
        return question.call_count, offer

    def test_no_crash_no_question(self):
        self.assertEqual(self.offer()[0], 0)

    def test_a_crash_last_run_or_exhausted_retries_ask_once(self):
        with patch.object(diagnostics, "native_crash_last_run", True):
            self.assertEqual(self.offer(Box.No)[0], 1)
        self.assertEqual(storage.config()["core_use"], "split")
        cores.fallbacks = 1
        asked, offer = self.offer()
        self.assertEqual((asked, offer._timer.isActive()), (1, False))
        self.assertEqual(storage.config()["core_use"], "efficiency")
        cores.pin_app.assert_called_once()

    def test_it_waits_while_busy_and_is_silent_when_already_on_efficiency_cores(self):
        cores.fallbacks = 1
        self.owner.busy = True
        asked, offer = self.offer()
        self.assertEqual((asked, offer._timer.isActive()), (0, True))
        self.owner.busy = False
        storage.save_config({"core_use": "efficiency"})
        self.assertEqual(self.offer()[0], 0)

    def test_one_core_type_never_starts_the_timer(self):
        with patch.object(cores, "layout", return_value=None):
            self.assertFalse(core_offer.CoreOffer(self.owner)._timer.isActive())


if __name__ == "__main__":
    unittest.main()
