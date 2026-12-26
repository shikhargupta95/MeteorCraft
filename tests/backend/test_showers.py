"""Radiant names: the shower active on the date whose drifted radiant is near."""
import unittest
from datetime import date

from meteor_align import showers
from meteor_align.showers import identify


class ShowerTests(unittest.TestCase):
    def test_every_shower_is_named_at_its_own_maximum(self):
        for code, (_, _, peak, ra, dec, _, _) in showers.SHOWERS.items():
            self.assertEqual(identify(ra, dec, date(2026, *peak)), code)

    def test_the_drift_reproduces_the_published_positions(self):
        # IMO table 6: the first and last in-season row of each shower, (month, day, RA, Dec)
        rows = {"QUA": ((12, 30, 226, 50), (1, 10, 234, 48)), "LYR": ((4, 15, 263, 34), (4, 30, 279, 34)),
                "ETA": ((4, 20, 323, -7), (5, 25, 353, 7)), "CAP": ((7, 5, 285, -16), (8, 10, 318, -6)),
                "SDA": ((7, 15, 329, -19), (8, 20, 356, -11)), "PER": ((7, 20, 11, 52), (8, 20, 57, 58)),
                "AUR": ((8, 30, 90, 39), (9, 5, 96, 39)), "SPE": ((9, 5, 43, 40), (9, 20, 59, 41)),
                "DRA": ((10, 10, 262, 54),), "ORI": ((10, 5, 85, 14), (11, 5, 105, 17)),
                "STA": ((9, 20, 18, 5), (11, 20, 64, 16)), "NTA": ((10, 20, 38, 18), (11, 30, 74, 24)),
                "LEO": ((11, 10, 147, 24), (11, 30, 159, 19)), "MON": ((12, 5, 98, 9), (12, 15, 105, 7)),
                "HYD": ((12, 5, 122, 3), (12, 20, 134, 0)), "GEM": ((12, 5, 103, 33), (12, 20, 118, 32)),
                "COM": ((12, 5, 148, 35), (1, 30, 198, 16)), "URS": ((12, 20, 217, 76), (12, 25, 217, 74))}
        self.assertEqual(rows.keys(), showers.SHOWERS.keys())
        for code, positions in rows.items():
            for month, day, ra, dec in positions:
                self.assertEqual(identify(ra, dec, date(2026, month, day)), code, (code, month, day))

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
