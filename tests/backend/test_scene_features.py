import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import cv2
import numpy as np
import tifffile

from meteor_align.scene_graph import ground_features, image_features


def texture():
    noise = np.random.default_rng(3).integers(0, 256, (300, 400), np.uint8)
    return cv2.GaussianBlur(noise, (0, 0), 3)


class GroundFeatureTests(unittest.TestCase):
    def test_features_stay_inside_the_region_in_full_size_pixels(self):
        mask = np.zeros((300, 400), np.uint8)
        mask[:, :250] = 1
        for denoise in (False, True):
            with self.subTest(denoise=denoise):
                points, descriptors, size = ground_features(texture(), mask, 800, denoise)
                self.assertEqual(((400, 300), len(points)), (size, len(descriptors)))
                self.assertGreaterEqual(len(points), 24)
                self.assertLess(points[:, 0].max(), 250)

    def test_regions_without_usable_detail_are_refused(self):
        tiny = np.zeros((300, 400), np.uint8)
        tiny[:5, :5] = 1
        everywhere = np.ones_like(tiny)
        for plane, mask in ((texture(), tiny), (np.full((300, 400), 9, np.uint8), everywhere)):
            with self.assertRaises(ValueError):
                ground_features(plane, mask, 400, False)

    def test_an_eight_bit_working_copy_matches_its_original(self):
        record = dict(source_bits=8, operation='uint16 = uint8 * 257; no added precision or colour conversion')
        image = np.repeat(texture()[..., None], 3, axis=2)
        mask = np.ones((300, 400), np.uint8)
        with TemporaryDirectory() as directory:
            original, copy = Path(directory) / 'a.tif', Path(directory) / 'b.tif'
            tifffile.imwrite(original, image, photometric='rgb')
            wide = image.astype(np.uint16) * 257
            tifffile.imwrite(copy, wide, photometric='rgb', description=json.dumps(record), metadata=None)
            np.testing.assert_array_equal(image_features(original, mask, 400)[1], image_features(copy, mask, 400)[1])
            wide[0, 0, 0] += 1
            tifffile.imwrite(copy, wide, photometric='rgb', description=json.dumps(record), metadata=None)
            with self.assertRaises(ValueError):
                image_features(copy, mask, 400)


if __name__ == '__main__':
    unittest.main()
