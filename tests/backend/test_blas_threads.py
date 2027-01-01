import os
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


class BlasThreadTests(unittest.TestCase):
    def test_the_app_limits_openblas_before_numpy_is_loaded(self):
        code = ("import os, sys; import meteorcraft_ui.watch; import meteor_align\n"
                "assert 'numpy' not in sys.modules, 'numpy loaded too early'\n"
                "import meteorcraft_ui.bootstrap\n"
                "assert os.environ['OPENBLAS_NUM_THREADS'] == '1'")
        env = {name: value for name, value in os.environ.items() if name != "OPENBLAS_NUM_THREADS"}
        env["PYTHONPATH"] = os.pathsep.join((str(ROOT), str(ROOT / "src")))
        result = subprocess.run([sys.executable, "-B", "-c", code], cwd=ROOT, env=env, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
