import copy
import json
import unittest
from types import SimpleNamespace

from meteorcraft_ui.application.edit_history import EditHistory
from meteorcraft_ui.application.project_copy import SHARED_EVIDENCE, json_text, snapshot_copy


def project():
    evidence = {name: [{"source": [1.5, 2.0], "hip": 7}] for name in SHARED_EVIDENCE}
    return {"name": "银河 \"a\"", "chart": {"own": [1]}, "empty": {}, "sources": [
        {"id": str(n), "stitch_alignment": {**copy.deepcopy(evidence), "camera": [1.0, None],
                                            "candidates": [{"id": "c", "decision": "accepted"}]}} for n in range(3)]}


class ProjectCopyTest(unittest.TestCase):
    def test_only_alignment_evidence_is_shared(self):
        original = project()
        copied = snapshot_copy(original)
        self.assertEqual(original, copied)
        before, after = original["sources"][0]["stitch_alignment"], copied["sources"][0]["stitch_alignment"]
        for name in before:
            self.assertEqual(name in SHARED_EVIDENCE, before[name] is after[name], name)
        self.assertIsNot(original["chart"], copied["chart"])
        after["candidates"][0]["decision"] = "rejected"
        after["holdout"] = []
        self.assertEqual(project(), original)

    def test_json_text_matches_the_standard_encoder(self):
        value = {"version": 1, "document": project(), "odd": {1: "x"}, "none": []}
        self.assertEqual(json.dumps(value, ensure_ascii=False, separators=(",", ":")), json_text(value))
        # Checksums already stored in recovery slots must stay valid.
        self.assertEqual(json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")),
                         json_text(value, canonical=True))
        for depth in range(5):
            with self.assertRaises(ValueError):
                nested = float("nan")
                for _ in range(depth):
                    nested = [nested]
                json_text(nested)

    def test_undo_and_redo_restore_edits_beside_and_inside_shared_evidence(self):
        active, history = SimpleNamespace(original=project(), loaded=project()), EditHistory()
        states = [copy.deepcopy([active.original, active.loaded])]

        def decide(model):
            model["candidates"][0]["decision"] = "rejected"

        def realign(model):
            model.update(holdout=[], chart={"size": [1, 2]})

        for change in (decide, realign, lambda model: model.pop("base_identity")):
            with history.edit(active):
                for name in ("original", "loaded"):
                    document = copy.deepcopy(getattr(active, name))
                    change(document["sources"][1]["stitch_alignment"])
                    setattr(active, name, document)
            states.append(copy.deepcopy([active.original, active.loaded]))
        for redo, expected in ((False, states[-2::-1]), (True, states[1:])):
            for state in expected:
                self.assertTrue(history.move(active, redo))
                self.assertEqual(state, [active.original, active.loaded])


if __name__ == "__main__":
    unittest.main()
