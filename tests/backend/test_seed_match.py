"""The feature homography is only a starting pose; weak evidence must not produce one."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np
import tifffile
from PIL import ImageCms

from meteor_align import seed_match
from meteor_align.catalog_failure import CatalogSolveFailure

ICC = ImageCms.ImageCmsProfile(ImageCms.createProfile('sRGB')).tobytes()


def texture(seed=0, size=(600, 800)):
    noise = np.random.default_rng(seed).uniform(0, 1, size).astype(np.float32)
    smooth = cv2.GaussianBlur(noise, (0, 0), 3)
    return ((smooth - smooth.min()) / np.ptp(smooth) * 60000).astype(np.uint16)


class SeedMatchTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def write(self, name, gray):
        path = self.folder / name
        tifffile.imwrite(path, np.dstack([gray] * 3), photometric='rgb', iccprofile=ICC)
        return str(path)

    def test_homography_maps_source_pixels_to_the_reference(self):
        image = texture()
        shift = np.array([[1, 0, 30.], [0, 1, -18.], [0, 0, 1.]])
        moved = cv2.warpPerspective(image, shift, (800, 600))
        source, reference = self.write('a.tif', image), self.write('b.tif', moved)
        matrix, report = seed_match.match_seed(source, reference)
        matrix /= matrix[2, 2]
        np.testing.assert_allclose(matrix, shift, atol=.3)
        self.assertGreaterEqual(report['inliers'], 24)
        mask = np.zeros((320, 320), np.uint8)
        mask[:200] = 1
        points = seed_match.features(source, tuple(seed_match.signature(source)), mask.tobytes())[0]
        self.assertLess(points[:, 1].max(), 600 * 200 / 320)

    def test_flat_unrelated_or_concentrated_images_give_no_seed(self):
        flat = self.write('flat.tif', np.full((600, 800), 500, np.uint16))
        with self.assertRaises(CatalogSolveFailure) as caught:
            seed_match.match_seed(flat, flat)
        self.assertEqual(caught.exception.flags, ['insufficient_seed_features'])
        spot = np.full((600, 800), 500, np.uint16)
        spot[100:104, 100:104] = 60000
        with self.assertRaises(CatalogSolveFailure):
            seed_match.match_seed(self.write('spot.tif', spot), flat)
        with self.assertRaises(CatalogSolveFailure) as caught:
            seed_match.match_seed(self.write('a.tif', texture(1)), self.write('b.tif', texture(2)))
        self.assertIn(caught.exception.flags[0], ('reference_overlap', 'seed_geometry'))
        image = texture(3)
        corner = np.full((600, 800), 30000, np.uint16)
        corner[:90, :120] = image[:90, :120]
        with self.assertRaises(CatalogSolveFailure):
            seed_match.match_seed(self.write('c.tif', corner), self.write('d.tif', corner))
        source = self.write('e.tif', image)
        with self.assertRaisesRegex(ValueError, '输入改变'):
            seed_match.features(source, ('stale',), None)


if __name__ == '__main__':
    unittest.main()
