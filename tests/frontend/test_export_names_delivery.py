"""Run real deliveries in English, and resume or collect them across a language change."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

import test_export_session
from meteorcraft_ui.backend import tasks

EN_FORMAL = {"01_base.tif", "02_meteor_layer.tif", "03_composite.tif"}
ZH_FORMAL = {"01_全景底图.tif", "02_流星合并透明层.tif", "03_完整合成图.tif"}
EN_LAYER = {"meteor_layer_celestial.tif", "meteor_layer_celestial_mask.tif"}
ZH_LAYER = {"流星合并层_天球校准.tif", "流星合并层_天球校准_mask.tif"}


class ExportNameDeliveryTest(test_export_session.ExportCase, unittest.TestCase):
    setUp = test_export_session.MeteorExportTest.setUp
    _project = test_export_session.MeteorExportTest._project
    _run = test_export_session.MeteorExportTest._run
    _review = test_export_session.MeteorExportTest._review

    def _adopted(self, **settings):
        self._project()
        self._run("meteor_detect")
        self.session.set_meteor_candidate_decisions("trail", "accepted")
        self._run("meteor_adopt")
        output = self.folder / "deliveries"
        output.mkdir()
        self.session.set_export_settings({"route": "B", "output_directory": str(output), **settings})
        report = self._run("export_inspect")["inspection"]
        self.assertTrue(report["can_export"], report)

    def _published(self, request, result, names):
        delivered = self.session.apply_processing_result(request, result)
        self.assertEqual(delivered["state"], "completed", delivered)
        paths = [Path(item["path"]) for item in delivered["delivery"]["files"]]
        self.assertEqual({path.name for path in paths}, names)
        self.assertEqual({path.name for path in paths[0].parent.iterdir()}, names)

    def _resume_across(self, before, after, total, names):
        real = tasks.resume_request

        def switch(*args):
            os.environ["METEOR_LANG"] = after
            return real(*args)

        with patch.dict(os.environ, METEOR_LANG=before), patch.object(tasks, "resume_request", switch):
            request, _, result = self._interrupt_and_resume(total=total)
            self._published(request, result, names)

    def test_resume_started_in_chinese_delivers_english_names(self):
        self._adopted()
        self._resume_across("zh", "en", 2, EN_FORMAL)

    def test_layer_resume_started_in_english_delivers_chinese_names(self):
        self._adopted(meteor_layer_only=True)
        self._resume_across("en", "zh", 2, ZH_LAYER)

    def test_layer_delivery_in_english(self):
        with patch.dict(os.environ, METEOR_LANG="en"):
            self._adopted(meteor_layer_only=True)
            request, _, result = self._deliver()
            self._published(request, result, EN_LAYER)

    def test_collect_accepts_a_worker_that_ran_in_the_other_language(self):
        with patch.dict(os.environ, METEOR_LANG="en"):
            self._adopted()
            request = self.session.create_processing_request("export_run")
            launch = self.session.run_processing_request(request)
            launch["process"]["environment"]["METEOR_LANG"] = "zh"
            with patch.object(self.session, "create_processing_request", lambda kind: request), \
                    patch.object(self.session, "run_processing_request", lambda req: launch):
                _, _, result = self._deliver()
            self._published(request, result, ZH_FORMAL)

    def test_hydrogen_alpha_deliveries_in_english(self):
        from meteor_align.project import signature
        with patch.dict(os.environ, METEOR_LANG="en"):
            _, base, _ = self._project()
            signal = np.full((384, 512), 18000, np.uint16)
            ha = self.folder / "ha.tif"
            tifffile.imwrite(ha, signal)
            self.session.set_ha_state(dict(
                base=dict(kind="external", path=str(base), signature=signature(base)[1:]),
                layers=[dict(path=str(ha), signature=signature(ha)[1:], mode="identity",
                             model={"kind": "identity"}, status="ready")]))
            output = self.folder / "deliveries"
            output.mkdir()
            keys = ("base_tif", "ha_rgb", "ha_merged", "ha_aligned")
            self.session.set_export_settings(dict(output_directory=str(output), include_meteors=False,
                                                  **dict.fromkeys(keys, True)))
            self._run("export_inspect")
            result = self._run("export_run")
            self.assertEqual({row["filename"] for row in result["delivery"]["files"]},
                             {"base.tif",
                              Path(base).stem + "_Ha_composite.tif", "Ha_merged_mono.tif", "ha_Ha_aligned.tif"})

    def test_celestial_meteors_with_hydrogen_alpha_in_english(self):
        # This route collects the worker's "成品" folder, whose name is never translated.
        with patch.dict(os.environ, METEOR_LANG="en"):
            test_export_session.MeteorExportTest.test_celestial_project_with_optional_ha_products(self)
        self.assertEqual({path.name for path in self.folder.glob("MeteorCraft_*/*.tif")},
                         {"01_base.tif", "02_meteor_layer.tif", "03_composite.tif", "ha_Ha_aligned.tif"})


if __name__ == "__main__":
    unittest.main()
