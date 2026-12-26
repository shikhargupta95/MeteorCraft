import unittest
from unittest.mock import patch

import numpy as np

from meteor_align import core
from meteor_align.centroids import fitted_star_points


class FittedStarTests(unittest.TestCase):
    def test_seeds_are_refined_and_unusable_patches_dropped(self):
        yy, xx = np.mgrid[:60, :100]
        star = 20000 * np.exp(-((xx - 30.4) ** 2 + (yy - 25.7) ** 2) / (2 * 1.5 ** 2))
        plane = 1000 + star
        plane[20:31, 60:71] = 65535  # saturated blob
        image = np.repeat(plane[..., None], 3, axis=2)
        seeds = [(30, 26), (2, 2), (65, 25), (85, 45)]  # good, edge, saturated, flat sky
        with patch.object(core, 'star_points', return_value=np.array(seeds, float)):
            points = fitted_star_points(image)
        self.assertEqual((1, 2), points.shape)
        np.testing.assert_allclose(points[0], [30.4, 25.7], atol=.1)


if __name__ == '__main__':
    unittest.main()
