"""App loggers reach the managed software log; stages are logged once per change."""
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from meteor_align import storage
from meteorcraft_ui import diagnostics


class SoftwareLogTests(unittest.TestCase):
    def tearDown(self):
        for name in ("meteor_align", "meteorcraft_ui"):
            logger = logging.getLogger(name)
            for handler in [h for h in logger.handlers if isinstance(h, storage._SoftwareLog)]:
                logger.removeHandler(handler)
            logger.setLevel(logging.NOTSET)

    def test_only_warnings_are_recorded_until_the_setting_asks_for_more(self):
        with TemporaryDirectory() as root, patch.dict(os.environ, {
                "METEOR_CACHE_ROOT": str(Path(root).resolve()),
                "METEOR_CONFIG_HOME": str(Path(root).resolve() / "settings")}):
            os.environ.pop("METEOR_LOG_LEVEL", None)
            storage.install_logging()
            log = logging.getLogger("meteor_align.x")
            log.info("quiet by default")
            log.warning("always kept")
            storage.save_config({"diagnostic_logging": True})  # takes effect without a restart
            log.info("now recorded")
            text = "".join(path.read_text("utf-8") for path in Path(root).rglob("software-*.log"))
        self.assertNotIn("quiet by default", text)
        self.assertIn("always kept", text)
        self.assertIn("now recorded", text)

    def test_app_records_stages_and_errors_reach_the_log(self):
        with TemporaryDirectory() as root, patch.dict(os.environ, {"METEOR_CACHE_ROOT": root,
                                                                   "METEOR_LOG_LEVEL": "INFO"}):
            storage.install_logging()
            storage.install_logging()  # installing twice must not duplicate lines
            logging.getLogger("meteor_align.sky_segment").info("gpu session")
            logging.getLogger("meteor_align.sky_segment").debug("hidden at INFO")
            diagnostics._last_stage[0] = None
            for message in ("remap", "remap", "blend"):
                diagnostics.stage("stitch", message)
            try:
                raise ZeroDivisionError("boom")
            except ZeroDivisionError:
                logging.getLogger("meteorcraft_ui.tasks").exception("task failed")
            with self.assertLogs("tetra3", logging.WARNING):  # third-party loggers are not routed
                logging.getLogger("tetra3.Tetra3").warning("not ours")
            text = "".join(path.read_text("utf-8") for path in Path(root).rglob("software-*.log"))
        self.assertEqual(text.count("[INFO meteor_align.sky_segment] gpu session"), 1)
        self.assertNotIn("hidden at INFO", text)
        self.assertEqual(text.count("stitch · remap"), 1)
        self.assertIn("stitch · blend", text)
        self.assertIn("[ERROR meteorcraft_ui.tasks] task failed", text)
        self.assertIn("ZeroDivisionError: boom", text)
        self.assertNotIn("not ours", text)

    def test_level_override_and_no_cache_root(self):
        with TemporaryDirectory() as root, patch.dict(os.environ, {"METEOR_CACHE_ROOT": root, "METEOR_LOG_LEVEL": "debug"}):
            storage.install_logging()
            logging.getLogger("meteor_align.x").debug("now visible")
            text = "".join(path.read_text("utf-8") for path in Path(root).rglob("software-*.log"))
        self.assertIn("now visible", text)
        self.tearDown()
        with patch.dict(os.environ, {}, clear=True):
            storage.install_logging()
        self.assertFalse(any(isinstance(h, storage._SoftwareLog) for h in logging.getLogger("meteor_align").handlers))


if __name__ == "__main__":
    unittest.main()
