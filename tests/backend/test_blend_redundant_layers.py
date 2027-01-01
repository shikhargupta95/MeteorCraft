"""Enblend aborts on a layer that a second pass leaves almost, but not exactly, covered."""
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from meteor_align import desktop_stitch


class RedundantLayerBlendTests(TestCase):
    def blend(self, folder, failure):
        calls = []

        def run(stage, executable, *args, **kwargs):
            calls.append(args)
            if len(calls) == 1:
                (folder / 'blend.log').write_text(failure)
                raise ValueError('enblend failed')

        native = Mock(folder=folder, cancelled=lambda: False, on_composition_frame=None, find_redundant=False)
        native.run.side_effect = run
        layout = Mock(crop=(0, 64, 0, 64), wrap=False, ground=None)
        prefix = 'meteor_align.desktop_stitch.'
        with patch(prefix + '_remap_layers', return_value=[folder / 'layer-0000.tif']), \
                patch(prefix + '_remap_coverage', return_value=nullcontext(((0, 0), (0, 0), None, [], []))), \
                patch(prefix + '_verify_blend'):
            try:
                desktop_stitch._blend(native, layout, 1, b'', lambda message: None)
            finally:
                self.calls = calls

    def test_black_coarse_mask_retries_blend_on_the_fine_grid(self):
        with TemporaryDirectory() as tmp:
            self.blend(Path(tmp), 'enblend: mask is entirely black, but white image was not identified as redundant')
        self.assertEqual(len(self.calls), 2)
        self.assertNotIn('--fine-mask', self.calls[0])
        self.assertEqual(self.calls[1][0], '--fine-mask')
        self.assertEqual(self.calls[1][1:], self.calls[0])

    def test_other_enblend_failures_are_not_retried(self):
        with TemporaryDirectory() as tmp, self.assertRaises(ValueError):
            self.blend(Path(tmp), 'enblend: error: out of memory')
        self.assertEqual(len(self.calls), 1)
