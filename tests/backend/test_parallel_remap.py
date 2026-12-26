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
