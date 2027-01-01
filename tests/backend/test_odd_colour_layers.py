"""A layer whose colour disagrees with the layers overlapping it is reported, never dropped."""
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np
import tifffile

from meteor_align import desktop_stitch


def write_layers(folder, tints):
    paths = []
    for i, tint in enumerate(tints):
        layer = np.full((64, 64, 4), (20000, 20000, 20000, 65535), np.uint16)
        layer[32:, :, 2] = int(20000 * tint)
        path = folder / f'layer-{i:04d}.tif'
        tifffile.imwrite(path, layer, extratags=[(286, 'd', 1, 0, False), (287, 'd', 1, 0, False)],
                         resolution=(1, 1))
        paths.append(path)
    return paths


class OddColourLayerTests(TestCase):
    def test_violet_ground_in_one_layer_is_found(self):
        with TemporaryDirectory() as tmp:
            layers = write_layers(Path(tmp), [1, 1, 2.2, 1, 1])
            odd = desktop_stitch._odd_colour_layers(layers, lambda: False)
        self.assertEqual([i for i, _ in odd], [2])

    def test_consistent_layers_report_nothing(self):
        with TemporaryDirectory() as tmp:
            layers = write_layers(Path(tmp), [1, 1.05, 0.97, 1, 1.02])
            self.assertEqual(desktop_stitch._odd_colour_layers(layers, lambda: False), [])

    def test_blend_warns_with_photo_names_and_keeps_every_layer(self):
        messages = []
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            layers = write_layers(folder, [1, 1, 2.2, 1, 1])
            native = Mock(find_redundant=False, folder=folder, cancelled=lambda: False, on_composition_frame=None)
            layout = Mock(ground=None, crop=(0, 64, 0, 64), wrap=False)
            prefix = 'meteor_align.desktop_stitch.'
            with patch(prefix + '_remap_layers', return_value=layers), \
                    patch(prefix + '_remap_coverage', return_value=nullcontext(((0, 0), (0, 0), None, [], []))), \
                    patch(prefix + '_verify_blend'):
                desktop_stitch._blend(native, layout, 5, b'', messages.append,
                                      paths=[Path(f'D:/x/_DSC{n}.tif') for n in range(2494, 2499)])
        self.assertTrue(any('_DSC2496' in m and '_DSC2495' not in m for m in messages))
        self.assertEqual(sum(str(a).startswith('layer-') for a in native.run.call_args.args), 5)
