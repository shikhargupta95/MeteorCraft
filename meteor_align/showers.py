"""Names for radiants: the major annual showers, by date and position. Pure numpy.

Source: IMO 2026 Meteor Shower Calendar (IMO INFO 3-25), https://www.imo.net/files/meteor-shower/cal2026.pdf,
whose codes are the IAU Meteor Data Center's. Activity, maximum and radiant (J2000) are Table 5; the daily
drift is the slope of Table 6's positions around the maximum. Left out: the antihelion source (not a
shower), daytime and minor showers, and kappa Cygnids (Tables 5 and 6 disagree on its position).
"""
from datetime import date

import numpy as np

from .i18n import tr

# code: active from, to, maximum (month, day); radiant RA, Dec at maximum; drift in RA, Dec per day (deg)
SHOWERS = {
    "QUA": ((12, 28), (1, 12), (1, 3), 230, 49, .6, -.2),
    "LYR": ((4, 14), (4, 30), (4, 22), 271, 34, 1.1, 0),
    "ETA": ((4, 19), (5, 28), (5, 6), 338, -1, .9, .4),
    "CAP": ((7, 3), (8, 15), (7, 31), 307, -10, .9, .3),
    "SDA": ((7, 12), (8, 23), (7, 31), 340, -16, .7, .25),
    "PER": ((7, 17), (8, 24), (8, 13), 48, 58, 1.3, .15),
    "AUR": ((8, 28), (9, 5), (9, 1), 91, 39, 1.1, 0),
    "SPE": ((9, 5), (9, 21), (9, 9), 48, 40, 1., 0),
    "DRA": ((10, 6), (10, 10), (10, 9), 262, 54, 0, 0),
    "ORI": ((10, 2), (11, 7), (10, 21), 95, 16, .7, .1),
    "STA": ((9, 20), (11, 20), (11, 5), 52, 15, .8, .2),
    "NTA": ((10, 20), (12, 10), (11, 12), 58, 22, .9, .2),
    "LEO": ((11, 6), (11, 30), (11, 17), 152, 22, .6, -.4),
    "MON": ((12, 1), (12, 19), (12, 9), 100, 8, .7, -.2),
    "HYD": ((12, 3), (12, 20), (12, 9), 125, 2, .8, -.2),
    "GEM": ((12, 4), (12, 20), (12, 14), 112, 33, 1., -.1),
    "COM": ((12, 4), (1, 30), (12, 23), 164, 29, .9, -.4),
    "URS": ((12, 17), (12, 26), (12, 22), 217, 76, 0, 0),
}
# The table is rounded to 1 deg and its drift is linear; a fit adds its own error and ignores zenith
# attraction (usually under 1 deg). Further off than this, a name would be a guess.
MATCH_DEG = 5.


def _days_from(day, month_day):
    """Days from the nearest `month_day` to `day`, across New Year."""
    return min((day - date(day.year + k, *month_day) for k in (-1, 0, 1)), key=abs).days


def identify(ra, dec, day):
    """The code of the shower active on `day` whose drifted radiant is nearest (ra, dec), or None."""
    best, found = MATCH_DEG, None
    here = np.radians([ra, dec])
    for code, (first, last, peak, peak_ra, peak_dec, drift_ra, drift_dec) in SHOWERS.items():
        offset = _days_from(day, peak)
        anchor = date(2001, *peak)  # the period's ends, counted from the maximum in a year without a leap day
        start, end = -_days_from(anchor, first), -_days_from(anchor, last)
        if not start <= offset <= end:
            continue
        there = np.radians([peak_ra + drift_ra * offset, peak_dec + drift_dec * offset])
        cosine = (np.sin(here[1]) * np.sin(there[1])
                  + np.cos(here[1]) * np.cos(there[1]) * np.cos(here[0] - there[0]))
        off = np.degrees(np.arccos(np.clip(cosine, -1, 1)))
        if off <= best:
            best, found = off, code
    return found


def label(code):
    """"Geminids (GEM)" in the interface language."""
    names = {
        "QUA": tr("象限仪座流星雨"), "LYR": tr("天琴座流星雨"), "ETA": tr("宝瓶座 η 流星雨"),
        "CAP": tr("摩羯座 α 流星雨"), "SDA": tr("宝瓶座 δ 南流星雨"), "PER": tr("英仙座流星雨"),
        "AUR": tr("御夫座流星雨"), "SPE": tr("九月英仙座 ε 流星雨"), "DRA": tr("天龙座流星雨"),
        "ORI": tr("猎户座流星雨"), "STA": tr("金牛座南流星雨"), "NTA": tr("金牛座北流星雨"),
        "LEO": tr("狮子座流星雨"), "MON": tr("麒麟座流星雨"), "HYD": tr("长蛇座 σ 流星雨"),
        "GEM": tr("双子座流星雨"), "COM": tr("后发座流星雨"), "URS": tr("小熊座流星雨"),
    }
    return f"{names[code]} ({code})"
