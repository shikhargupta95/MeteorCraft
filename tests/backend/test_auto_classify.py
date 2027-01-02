from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from meteor_align import auto_classify, sky_segment


def star_field(path, rows):
    image = np.full((512, 1024), 2000, np.float32)
    yy, xx = np.mgrid[-4:5, -4:5]
    spot = 30000 * np.exp(-(xx ** 2 + yy ** 2) / 4)
    for y in rows:
        for x in range(30, 1000, 42):
            image[y - 4:y + 5, x - 4:x + 5] += spot
    image += np.random.default_rng(1).normal(0, 100, image.shape)
    pixels = np.repeat(image.astype(np.uint16)[..., None], 3, axis=2)
    tifffile.imwrite(path, pixels, photometric='rgb')
    return str(path)


class ClassificationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)

    def test_star_spread_suggests_the_role(self):
        cases = dict(sky=range(30, 500, 40), mixed=(30, 70, 190, 230), unclassified=(30,))
        for role, rows in cases.items():
            with self.subTest(role):
                result = auto_classify.classify_image(star_field(self.folder / f'{role}.tif', rows))
                self.assertEqual(role, result['suggested_role'])

    def test_only_three_channel_integer_pictures_are_classified(self):
        path = self.folder / 'grey.tif'
        tifffile.imwrite(path, np.zeros((16, 16), np.uint16))
        with self.assertRaises(ValueError):
            auto_classify.classify_image(path)

    def test_a_missing_segmentation_model_falls_back_to_the_stars(self):
        item = dict(path=star_field(self.folder / 'a.tif', range(30, 500, 40)))
        with patch.object(sky_segment, 'segment_summary', side_effect=RuntimeError('no model')):
            result = auto_classify.classification_for(item)
        self.assertEqual(('sky', 'no model'), (result['suggested_role'], result['model_error']))
        self.assertFalse(auto_classify.apply_suggestion(item, result))
        self.assertNotIn('content_role', item)

    def test_model_and_star_evidence_together_decide(self):
        def role(sky, ground, uncertain, stars, cells):
            result = sky_segment.combine_evidence(
                dict(star_candidates=stars, occupied_cells=cells),
                dict(sky_fraction=sky, ground_fraction=ground, uncertain_fraction=uncertain))
            return result['suggested_role'], result.get('sky_edge_exclusion_suggested')

        self.assertEqual(('sky', True), role(.98, .015, .005, 100, 20))
        self.assertEqual(('mixed', None), role(.5, .45, .05, 10, 2))
        self.assertEqual(('sky', False), role(.996, .001, .003, 100, 20))
        self.assertEqual(('unclassified', None), role(.3, .1, .6, 100, 20))


if __name__ == '__main__':
    unittest.main()
