import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from meteor_align.recovery import RecoveryStore


class RecoveryStoreTests(unittest.TestCase):
    def test_three_slots_rotate_and_keep_the_latest_three_states(self):
        with TemporaryDirectory() as directory:
            store = RecoveryStore(Path(directory) / 'recovery')
            project = dict(step=0)
            written = []
            for step in range(5):
                project['step'] = step
                written.append(store.write(project, 'night.json'))
            self.assertEqual(3, len(set(written)))
            self.assertTrue(all(a != b for a, b in zip(written, written[1:])))
            saved = [json.loads(p.read_text(encoding='utf-8')) for p in set(written)]
            self.assertEqual({2, 3, 4}, {s['step'] for s in saved})
            self.assertEqual({'night.json'}, {s['recovery']['original_project'] for s in saved})
            self.assertEqual(dict(step=4), project)
            self.assertIs(project, store.owner)

    def test_unsaved_project_has_no_original_path(self):
        with TemporaryDirectory() as directory:
            path = RecoveryStore(directory).write(dict(sources=[]))
            self.assertIsNone(json.loads(path.read_text(encoding='utf-8'))['recovery']['original_project'])


if __name__ == '__main__':
    unittest.main()
