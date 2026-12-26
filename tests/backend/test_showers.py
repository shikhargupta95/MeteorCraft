"""Radiant names: the shower active on the date whose drifted radiant is near."""
import unittest
from datetime import date

from meteor_align import showers
from meteor_align.showers import identify


class ShowerTests(unittest.TestCase):
    def test_every_shower_is_named_at_its_own_maximum(self):
        for code, (_, _, peak, ra, dec, _, _) in showers.SHOWERS.items():
            self.assertEqual(identify(ra, dec, date(2026, *peak)), code)

    def test_the_radiant_drifts_with_the_date(self):
        # IMO table 6: the Perseids are at 11, +52 on July 20, 40 deg from their place at maximum
        self.assertEqual(identify(11, 52, date(2026, 7, 20)), "PER")
        self.assertIsNone(identify(48, 58, date(2026, 7, 20)))

    def test_activity_across_new_year(self):
        self.assertEqual(identify(226, 50, date(2026, 12, 30)), "QUA")
        self.assertEqual(identify(198, 16, date(2027, 1, 30)), "COM")

    def test_no_name_out_of_season_or_away_from_every_radiant(self):
        self.assertIsNone(identify(112, 33, date(2026, 6, 14)))
        self.assertIsNone(identify(112, 40, date(2026, 12, 14)))  # 7 deg from the Geminids
        self.assertEqual(identify(114.5, 32.2, date(2026, 12, 15)), "GEM")


if __name__ == "__main__":
    unittest.main()
