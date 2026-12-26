from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from meteor_align.flow_state import identity


class FlowIdentityTests(unittest.TestCase):
    def test_identity_follows_inputs_and_settings_but_ignores_disabled_hints(self):
        with TemporaryDirectory() as directory:
            photo = Path(directory) / 'a.tif'
            photo.write_bytes(b'1')
            project = dict(sources=[dict(path=str(photo))], catalog_solver_settings=dict(focal_mm=14))
            first = identity(project)
            self.assertEqual(first, identity(project))

            project['catalog_solver_settings']['hint_regions'] = ['Orion']
            self.assertEqual(first, identity(project))
            project['catalog_solver_settings']['hint_search_enabled'] = True
            self.assertNotEqual(first, identity(project))
            project['catalog_solver_settings'] = dict(focal_mm=24)
            self.assertNotEqual(first, identity(project))
            project['catalog_solver_settings'] = dict(focal_mm=14)

            photo.write_bytes(b'22')
            changed = identity(project)
            self.assertNotEqual(first, changed)
            photo.unlink()
            missing = identity(project)
            self.assertNotIn(missing, (first, changed))
            self.assertEqual(missing, identity(project))


if __name__ == '__main__':
    unittest.main()
