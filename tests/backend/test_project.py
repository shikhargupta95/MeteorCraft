import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from meteor_align import project as store
from meteor_align.groups import normalize_groups

SQUARE = [[10, 10], [50, 10], [50, 50], [10, 50]]


class LoadTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name).resolve()
        for name in ('base.tif', 'a.tif', 'anchor.tif'):
            (self.folder / name).write_bytes(name.encode())

    def data(self, *sources, **extra):
        return dict(schema_version=1, reference='base.tif', sources=list(sources), **extra)

    def aligned(self, name='a', **extra):
        item = dict(id=name, path=f'{name}.tif', matrix=np.eye(3).tolist(), status='已对齐', **extra)
        item['binding'] = store.binding(self.folder / item['path'], self.folder / 'base.tif')
        return item

    def load(self, *sources, **extra):
        return store.load_project_data(self.data(*sources, **extra), self.folder)

    def test_paths_and_defaults_are_resolved_against_the_project_folder(self):
        path = self.folder / 'night.json'
        store.save_project(path, self.data(dict(id='a', path='a.tif', original_path='a.tif')))
        item = store.load_project(path)['sources'][0]
        self.assertEqual(str(self.folder / 'a.tif'), item['path'])
        self.assertEqual(item['path'], item['original_path'])
        self.assertEqual((True, [], 12, 0), (item['enabled'], item['polygons'], item['feather_px'], item['expansion_px']))

    def test_damaged_projects_are_refused(self):
        good = dict(id='a', path='a.tif')
        bad = dict(
            version=dict(schema_version=2, sources=[]),
            duplicate=self.data(dict(good), dict(good)),
            unsafe=self.data(dict(good, id='a/b')),
            expansion=self.data(dict(good, expansion_px=201)),
            feather=self.data(dict(good, feather_px=501)),
            polygon=self.data(dict(good, polygons=[[[0, 0], [1, 1]]])),
            matrix=self.data(dict(good, matrix=np.zeros((3, 3)).tolist())),
        )
        for name, data in bad.items():
            with self.subTest(name), self.assertRaises(ValueError):
                store.load_project_data(data, self.folder)

    def test_a_still_valid_alignment_survives_and_a_changed_photo_drops_it(self):
        self.assertIn('matrix', self.load(self.aligned())['sources'][0])
        stale = self.aligned()
        (self.folder / 'a.tif').write_bytes(b'edited')
        item = self.load(stale)['sources'][0]
        self.assertNotIn('matrix', item)
        self.assertEqual('待对齐', item['status'])

    def test_a_no_streaks_mark_lasts_until_the_photo_the_detector_or_a_drawn_selection_changes(self):
        from meteor_align import meteor_detect
        mark = lambda **extra: dict(id='a', path='a.tif', no_candidates=dict(
            signature=store.signature(self.folder / 'a.tif'), version=meteor_detect.VERSION), **extra)
        self.assertIn('no_candidates', self.load(mark())['sources'][0])
        self.assertNotIn('no_candidates', self.load(mark(polygons=[SQUARE]))['sources'][0])
        item = mark()
        item['no_candidates']['version'] = 'older'
        self.assertNotIn('no_candidates', self.load(item)['sources'][0])
        stale = mark()
        (self.folder / 'a.tif').write_bytes(b'edited')
        self.assertNotIn('no_candidates', self.load(stale)['sources'][0])

    def test_unapproved_manual_calibration_and_a_missing_anchor_are_not_reused(self):
        reference = self.folder / 'base.tif'
        self.assertFalse(store.reusable(self.aligned(calibration=dict(mode='manual')), reference))
        anchored = self.aligned(calibration=dict(anchor_signature=store.signature(self.folder / 'anchor.tif')))
        item = dict(anchored, path=str(self.folder / 'a.tif'))
        self.assertTrue(store.reusable(item, reference))
        (self.folder / 'anchor.tif').unlink()
        self.assertFalse(store.reusable(item, reference))

    def test_failed_frames_keep_their_error(self):
        item = self.load(dict(id='a', path='a.tif', status='失败', error='no stars'))['sources'][0]
        self.assertEqual(('失败', 'no stars'), (item['status'], item['error']))
        repaired = self.load(dict(id='a', path='a.tif', stitch_alignment=dict(x=1), stitch_migration_error='repair'))
        self.assertEqual(('待处理', 'repair'), (repaired['sources'][0]['status'], repaired['sources'][0]['error']))

    def test_stitch_alignment_without_its_base_must_be_redone(self):
        item = self.load(dict(id='a', path='a.tif', stitch_alignment=dict(x=1)))['sources'][0]
        self.assertEqual('待处理', item['status'])
        self.assertNotIn('stitch_alignment', item)
        reference = str(self.folder / 'base.tif')
        saved = [reference, 4, 5]
        ui = dict(selected_reference=dict(flavor='desktop_stitch', image=reference, image_signature=saved))
        (self.folder / 'base.tif').unlink()
        pair = [store.ALGORITHM, ['a'], saved]
        item = self.load(dict(id='a', path='a.tif', stitch_alignment=dict(x=1), binding=pair),
                         meteorcraft_ui=ui)['sources'][0]
        self.assertEqual(item['error'], item['stitch_migration_error'])
        self.assertIn('stitch_alignment', item)

    def test_group_calibration_is_dropped_when_its_anchor_no_longer_matches(self):
        groups = [dict(id='g', anchor_id='anchor')]
        anchor = dict(id='anchor', path='anchor.tif', group_id='g')
        signature = store.signature(self.folder / 'anchor.tif')

        def item(**calibration):
            record = dict(anchor_id='anchor', group_id='g', anchor_signature=signature, **calibration)
            return self.aligned(group_id='g', calibration=record)

        def kept(source, anchored=anchor):
            loaded = self.load(source, dict(anchored), groups=[dict(g) for g in groups])
            return 'matrix' in loaded['sources'][0]

        self.assertTrue(kept(item()))
        self.assertFalse(kept(item(anchor_manual_revision=2)))
        revised = dict(anchor, calibration=dict(revision=2, anchor_id='anchor', group_id='g',
                                                anchor_signature=signature))
        self.assertFalse(kept(item(anchor_manual_revision=2), revised))
        stale = item()
        stale['calibration']['anchor_signature'] = ['elsewhere', 0, 0]
        self.assertFalse(kept(stale))
        manual = self.aligned(group_id='g', calibration=dict(mode='manual', approved=True, group_id='other'))
        self.assertFalse(kept(manual))
        gone = item()
        (self.folder / 'anchor.tif').unlink()
        gone['calibration'].pop('anchor_signature')
        gone['binding'] = store.binding(self.folder / 'a.tif', self.folder / 'base.tif')
        self.assertFalse(kept(gone))

    def test_spherical_review_applies_to_stitched_and_standalone_external_bases(self):
        def check(record, **extra):
            return store.spherical_reference(dict(meteorcraft_ui=dict(selected_reference=record), **extra))
        self.assertFalse(store.spherical_reference({}))
        self.assertTrue(check(dict(flavor='desktop_stitch')))
        self.assertTrue(check(dict(flavor='external')))
        self.assertFalse(check(dict(flavor='external'), reference_astrometry=dict(kind='x')))


class SaveTests(unittest.TestCase):
    def test_nan_is_refused_without_touching_the_old_file(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'p.json'
            store.save_project(path, dict(a=1))
            with self.assertRaises(ValueError):
                store.save_project(path, dict(a=float('nan')))
            with patch.object(Path, 'unlink', side_effect=OSError('busy')), self.assertRaises(ValueError):
                store.save_project(path, dict(a=float('nan')))
            self.assertEqual(dict(a=1), json.loads(path.read_text(encoding='utf-8')))

    @unittest.skipUnless(os.name == 'nt', 'Windows path limit')
    def test_long_paths_get_the_extended_prefix(self):
        prefix = os.sep * 2 + '?' + os.sep
        local = store._json_io_path(Path('C:/' + 'x' * 300))
        self.assertTrue(str(local).startswith(prefix + 'C:'))
        share = store._json_io_path(Path('//server/share/' + 'x' * 300))
        self.assertTrue(str(share).startswith(prefix + 'UNC' + os.sep + 'server'))
        self.assertEqual(local, store._json_io_path(local))


class PictureTests(unittest.TestCase):
    def test_preview_keeps_or_flattens_transparency(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'a.tif'
            pixels = np.full((32, 64, 4), 65535, np.uint16)
            pixels[:, 32:, 3] = 0
            tifffile.imwrite(path, pixels, photometric='rgb', extrasamples='unassalpha')
            flat, size = store.read_preview(path)
            self.assertEqual(((64, 32), 3), (size, flat.shape[2]))
            self.assertEqual(65535, flat[0, 0, 0])
            self.assertLess(flat[0, -1, 0], 12000)
            kept, _ = store.read_preview(path, preserve_alpha=True)
            self.assertEqual((65535, 0), (kept[0, 0, 3], kept[0, -1, 3]))
        self.assertEqual([0, 255], store.display_rgb(np.array([0., 100.]), white=100).tolist())

    def test_selection_is_classified_and_composited_over_the_base(self):
        item = dict(polygons=[SQUARE], feather_px=0, matrix=np.eye(3).tolist())
        self.assertEqual('inside', store.region_status(item, (64, 64), (64, 64)))
        self.assertEqual('clipped', store.region_status(item, (64, 64), (30, 64)))
        self.assertEqual('outside', store.region_status(dict(item, matrix=[[1, 0, 500], [0, 1, 0], [0, 0, 1]]),
                                                        (64, 64), (64, 64)))
        with self.assertRaises(ValueError):
            store.region_status(dict(item, matrix=[[1, 0, float('nan')], [0, 1, 0], [0, 0, 1]]), (64, 64), (64, 64))

        base = np.full((64, 64, 3), 100., np.float32)
        source = np.full((64, 64, 4), 65535, np.float32)
        source[..., :3] = 200
        blended = store.composite(base, (64, 64), item, source, (64, 64))
        self.assertEqual((200, 100), (blended[30, 30, 0], blended[2, 2, 0]))
        preview = store.composite(base, (64, 64), item, source[..., :3], (64, 64), selected_only=False)
        self.assertAlmostEqual(150, float(preview[30, 30, 0]), delta=1)  # whole frame at half strength


if __name__ == '__main__':
    unittest.main()
