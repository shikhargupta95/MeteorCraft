"""Check that updating an axial sample preserves the other pixels and Nona metadata."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from meteor_align import stereo_axis
from meteor_align.stereo_axis import _write_pixel


class AxisStripTests(unittest.TestCase):
    def test_compressed_and_uncompressed_edge_strips_preserve_offsets_and_profile(self):
        colors = np.random.default_rng(81).integers(0, 65536, (37, 53, 4), dtype=np.uint16)
        colors[34, 26] = 0
        reference = colors.copy()
        reference[34, 26] = [29277, 28399, 29046, 65535]
        with TemporaryDirectory() as tmp:
            for compression, big in ((None, True), ('lzw', False), ('deflate', False)):
                with self.subTest(compression=compression):
                    path = Path(tmp) / '图层.tif'
                    tifffile.imwrite(path, colors, photometric='rgb', extrasamples='unassalpha',
                                     compression=compression, bigtiff=big, rowsperstrip=8,
                                     iccprofile=b'profile', extratags=[(286, '2I', 1, (13, 1), False)])
                    _write_pixel(path, 26, 34, reference[34, 26])
                    with tifffile.TiffFile(path) as tif:
                        self.assertEqual(tif.is_bigtiff, big)
                        self.assertEqual(tif.pages[0].tags[34675].value, b'profile')
                        self.assertEqual(tif.pages[0].tags['XPosition'].value, (13, 1))
                        np.testing.assert_array_equal(tif.asarray(), reference)


    def test_unsupported_layers_and_unreadable_strips_are_refused(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'rgb.tif'
            tifffile.imwrite(path, np.zeros((4, 4, 3), np.uint16), photometric='rgb')
            with self.assertRaisesRegex(ValueError, '无法更新'):
                _write_pixel(path, 0, 0, [0, 0, 0, 0])
            tifffile.imwrite(path, np.zeros((4, 4, 4), np.uint16), photometric='rgb', extrasamples='unassalpha')
            with patch.object(stereo_axis.ctypes, 'CDLL') as library, \
                 patch.object(stereo_axis, 'tool', return_value=path):
                library.return_value.TIFFOpenW.return_value = 0
                with self.assertRaisesRegex(OSError, '无法打开'):
                    _write_pixel(path, 0, 0, [0, 0, 0, 0])
                library.return_value.TIFFOpenW.return_value = 1
                library.return_value.TIFFReadEncodedStrip.return_value = 0
                with self.assertRaisesRegex(OSError, '读取'):
                    _write_pixel(path, 0, 0, [0, 0, 0, 0])
                library.return_value.TIFFReadEncodedStrip.return_value = 4 * 4 * 8
                library.return_value.TIFFWriteEncodedStrip.return_value = 0
                with self.assertRaisesRegex(OSError, '写入'):
                    _write_pixel(path, 0, 0, [0, 0, 0, 0])


class AxisRepairTests(unittest.TestCase):
    """Nona leaves the exact axis of an odd stereographic canvas empty; a tiny control chart fills it."""
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.pto = self.folder / 'layout.pto'
        self.pto.write_bytes(b'p f4 w21 h21 v180 S0,21,0,21 n"TIFF_m"\ni w40 h30\n')
        self.layer = self.folder / 'layer-0000.tif'
        self.other = self.folder / 'layer-0001.tif'
        for path, alpha in ((self.layer, 0), (self.other, 65535)):
            pixels = np.zeros((21, 21, 4), np.uint16)
            pixels[..., 3] = 65535
            pixels[10, 10, 3] = alpha
            tifffile.imwrite(path, pixels, photometric='rgb', extrasamples='unassalpha')
        self.runs, self.written = [], []
        test = self

        class Native:
            folder = self.folder
            inverse = np.array([[-1., -1.]])
            mapped = np.array([[3., 3.]])

            def transform(self, pto, rows, inverse=False):
                return self.inverse if pto == test.pto else self.mapped

            def run(self, stage, tool, *args):
                test.runs.append(Path(args[-1]).read_bytes())
                pixels = np.full((9, 9, 4), 1234, np.uint16)
                tifffile.imwrite(Path(args[-2]).with_name('sample-0000.tif'), pixels, photometric='rgb',
                                 extrasamples='unassalpha')
        self.native = Native()
        self.layout = type('Layout', (), dict(pto=self.pto, crop=(0, 21, 0, 21)))

    def repair(self):
        with patch.object(stereo_axis, '_write_pixel', side_effect=lambda *a: self.written.append(a)):
            stereo_axis.repair(self.native, self.layout, [self.layer, self.other])

    def test_only_the_missing_axis_sample_is_rendered_and_written(self):
        self.repair()
        (path, x, y, value), = self.written
        self.assertEqual((path, x, y, value.tolist()), (self.layer, 10, 10, [1234] * 4))
        row = self.runs[0].splitlines()[0]
        self.assertIn(b'f0 w9 h9 v', row)
        self.assertIn(b'S0,9,0,9', row)

    def test_nothing_is_touched_when_the_axis_is_not_affected(self):
        self.native.inverse = np.array([[5., 5.]])
        self.repair()
        self.native.inverse = np.array([[-1., -1.]])
        self.native.mapped = np.array([[np.nan, 0.]])
        self.repair()
        self.layout.crop = (0, 5, 0, 5)
        self.repair()
        self.pto.write_bytes(b'p f4 w20 h21 v180\n')
        self.repair()
        self.assertEqual((self.runs, self.written), ([], []))


if __name__ == "__main__":
    unittest.main()
