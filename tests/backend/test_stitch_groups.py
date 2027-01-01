import unittest
from pathlib import Path

from meteor_align.desktop_stitch import _separate_groups

PATHS = [Path(f'IMG_{i}.tif') for i in range(8)]


class SeparateGroups(unittest.TestCase):
    def test_names_the_photos_of_each_group_largest_first(self):
        # As the stitcher writes it: one group per line.
        message = _separate_groups('Found unconnected images!\nImage groups: \n[6], \n[0, 1, 2, 3, 4, 5], \n[7]\n', PATHS)
        self.assertLess(message.index('IMG_0.tif'), message.index('IMG_6.tif'))
        self.assertIn('IMG_5.tif', message)
        self.assertNotIn('IMG_2.tif', message)  # long groups show their first and last photo
        self.assertIn('IMG_7.tif', message)

    def test_other_failures_are_left_alone(self):
        self.assertIsNone(_separate_groups('bad allocation\n', PATHS))
        self.assertIsNone(_separate_groups('Image groups: \n[0, 99], \n[1]\n', PATHS))


if __name__ == '__main__':
    unittest.main()
