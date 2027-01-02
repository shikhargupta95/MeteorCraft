"""Closing the app while the base preview loads must not abort the process: the crash watcher would open it again."""
import os
import subprocess
import sys
import unittest

CHILD = """
import time
from PyQt5 import QtCore
import meteor_align.ha_adoption as adoption, meteor_align.project as project
from meteorcraft_ui.ui.preparation import _ExternalPreview
project.signature = lambda path: None
def slow(*_):
    time.sleep(.5)
    raise ValueError("late")
adoption.base_preview = slow
app = QtCore.QCoreApplication([])
job = _ExternalPreview(dict(image="", image_signature=None))
QtCore.QThreadPool.globalInstance().start(job)
time.sleep(.1)
"""


class QuitDuringPreviewTests(unittest.TestCase):
    def test_a_preview_that_ends_after_the_app_does_not_abort(self):
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(path for path in sys.path if path)}
        done = subprocess.run([sys.executable, "-c", CHILD], env=env, capture_output=True, text=True, timeout=60)
        self.assertEqual(done.returncode, 0, done.stderr)


if __name__ == "__main__":
    unittest.main()
