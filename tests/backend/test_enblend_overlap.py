"""Frames that show the same view end in a clear message, not Enblend's English one."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import tifffile

from meteor_align import desktop_stitch


class EnblendOverlapTest(unittest.TestCase):
    def test_near_total_overlap_is_explained(self):
        pixels = np.random.default_rng(1).integers(0, 60000, (600, 900, 3), np.uint16)
        with tempfile.TemporaryDirectory() as folder:
            for name, empty in (("a.tif", slice(897, 900)), ("b.tif", slice(0, 3))):
                alpha = np.full((600, 900, 1), 65535, np.uint16)
                alpha[:, empty] = 0
                tifffile.imwrite(Path(folder) / name, np.dstack([pixels, alpha]), photometric="rgb",
                                 extrasamples=["unassalpha"])
            native = desktop_stitch._Native(Path(folder), lambda: False)
            with self.assertRaises(ValueError) as caught:
                native.run("blend", "enblend", "-f", "900x600+0+0", "-o", "out.tif", "--", "a.tif", "b.tif")
        self.assertNotIn("excessive", str(caught.exception))
        self.assertIn("重叠", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
