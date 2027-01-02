"""The remap runs one nona process per photo when the machine allows, and one call otherwise."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from unittest import TestCase
from unittest.mock import Mock, patch

from meteor_align import desktop_stitch


class ParallelRemapTests(TestCase):
    def remap(self, jobs, produced=None):
        calls, lock = [], Lock()
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)

            def run(stage, executable, *args, **kwargs):
                with lock:
                    calls.append((stage, args))
                for i in ([args[args.index('-i') + 1]] if '-i' in args else range(produced or 5)):
                    (folder / f'layer-{i:04d}.tif').write_bytes(b'')

            native = Mock(folder=folder, cancelled=lambda: False)
            native.run.side_effect = run
            layout = Mock(crop=(0, 64, 0, 64), pto=folder / 'x.pto')
            with patch('meteor_align.performance.workers', return_value=jobs), \
                    patch.object(desktop_stitch, '_repair_stereo_axis'):
                layers = desktop_stitch._remap_layers(native, layout, 5, 'LZW')
        return calls, layers

    def test_one_process_per_photo_when_workers_allow(self):
        calls, layers = self.remap(4)
        self.assertEqual(sorted(args[args.index('-i') + 1] for _, args in calls), [0, 1, 2, 3, 4])
        self.assertEqual(len({stage for stage, _ in calls}), 5)
        self.assertEqual([p.name for p in layers], [f'layer-{i:04d}.tif' for i in range(5)])

    def test_single_call_when_only_one_worker_fits(self):
        calls, layers = self.remap(1)
        self.assertEqual([stage for stage, _ in calls], ['remap'])
        self.assertNotIn('-i', calls[0][1])
        self.assertEqual(len(layers), 5)


class PartitionedRemapTests(TestCase):
    def test_partitioned_remap_uses_one_process_per_photo(self):
        from meteor_align import partitioned_panorama
        calls = []
        with TemporaryDirectory() as tmp:
            parent = Path(tmp)

            def run(stage, executable, *args, **kwargs):
                calls.append(args)
                for i in ([args[args.index('-i') + 1]] if '-i' in args else range(3)):
                    (parent / 'band' / f'layer-{i:04}.tif').write_bytes(b'')

            with patch('meteor_align.performance.workers', return_value=3), \
                    patch.object(partitioned_panorama, '_Native') as native_class, \
                    patch.object(partitioned_panorama, '_export_layout', return_value=Mock(pto=parent / 'x.pto')), \
                    patch.object(partitioned_panorama, '_validate_alignment'), \
                    patch.object(partitioned_panorama, '_repair_stereo_axis'), \
                    patch.object(partitioned_panorama, '_remap_geometry', return_value=[]):
                native_class.return_value.run.side_effect = run
                native_class.return_value.folder = parent / 'band'
                partitioned_panorama._remap(parent, 'band', b'', (64, 64), ['a', 'b', 'c'], b'', lambda: False, True, None)
        self.assertEqual(sorted(a[a.index('-i') + 1] for a in calls), [0, 1, 2])
        self.assertTrue(all('DEFLATE' in a for a in calls))
