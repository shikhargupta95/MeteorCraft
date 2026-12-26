import json
from pathlib import Path
import unittest

import numpy as np

from meteor_align.local_checkpoint import LocalCheckpoint
from tests.tempcache import cache_root


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        import tempfile
        temp = tempfile.TemporaryDirectory(dir=cache_root())
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.recipe = self.folder / 'recipe.json'
        self.recipe.write_text('{}')

    def open(self, **options):
        checkpoint = LocalCheckpoint(self.folder / 'job', self.recipe, options.pop('settings', {}),
                                     [self.recipe], **options)
        self.addCleanup(checkpoint.close)
        return checkpoint

    def save(self, checkpoint):
        checkpoint.write(1, [dict(id='a')], b'icc', dict(layer=np.arange(4)))

    def test_saved_work_is_restored_and_protected(self):
        first = self.open()
        self.assertIsNone(first.read())
        with self.assertRaises(ValueError):
            self.open()
        self.save(first)
        first.close()
        record, arrays = self.open().read()
        self.assertEqual([0, 1, 2, 3], arrays['layer'].tolist())
        self.assertEqual('696363', record['icc_hex'])

    def test_changed_settings_and_missing_folders_refuse_to_resume(self):
        self.open().close()
        with self.assertRaises(ValueError):
            self.open(settings=dict(other=1))
        with self.assertRaises(ValueError):
            LocalCheckpoint(self.folder / 'absent', self.recipe, {}, [], strict_resume=True)

    def test_a_strict_resume_checks_the_slot_record(self):
        first = self.open()
        self.save(first)
        first.close()
        pointer = self.folder / 'job' / 'checkpoint.json'
        saved = json.loads(pointer.read_text(encoding='utf-8'))
        expected = dict(index=1, sha256=saved['sha256'])
        resumed = self.open(strict_resume=True)
        resumed.expect_resume(['a'], expected)
        self.assertEqual(1, resumed.read()[0]['index'])
        slot = self.folder / 'job' / f"slot-{saved['slot']}.json"
        slot.write_text(json.dumps(dict(saved, checks=[])), encoding='utf-8')
        with self.assertRaises(ValueError):
            resumed.read()
        resumed.expect_resume(['b'], expected)
        with self.assertRaises(ValueError):
            resumed.read()
        pointer.unlink()
        with self.assertRaises(ValueError):
            resumed.read()


if __name__ == '__main__':
    unittest.main()
