"""File names of every delivery, keyed by role; they follow the interface language.

The Chinese text is both the zh name and the en.json key, so it must not change:
older exports were written with exactly these names.
"""
from .i18n import LANGUAGES, _catalog, tr

# Celestial delivery, and its advanced layer-and-mask variant.
FORMAL = {"base": "01_全景底图.tif", "meteors": "02_流星合并透明层.tif", "composite": "03_完整合成图.tif"}
CELESTIAL = {"meteors": "流星合并层_天球校准.tif", "mask": "流星合并层_天球校准_mask.tif"}
# Panorama-composition delivery; any subset of roles may be written.
PAIR = {"meteors": "流星透明层.tif", "composite": "流星合成图.tif", "base": "全景底图.tif"}
HA = {"composite": "Hα_合成.tif", "merged": "合并_Ha_单通道.tif",
      "aligned_suffix": "_Ha_对齐", "mono_suffix": "_Ha_单通道", "composite_suffix": "_Ha_合成"}
RELATIVE = {"rgba": "素材-{index:04d}_RGBA.tif", "mask": "素材-{index:04d}_mask.tif",
            "merged_rgba": "相对叠加_RGBA.tif", "merged_mask": "相对叠加_mask.tif"}
FOLDERS = {"pair": "流星双图-", "sample": "流星小样-"}


def localized(table):
    """Role -> name in the current language."""
    return {role: tr(text) for role, text in table.items()}


def match(table, found):
    """Role -> name for the one language whose complete set is exactly `found`, else None.

    A delivery may have been written in the other language (resume, or recovery after
    a language change); mixed or partial sets are never accepted.
    """
    for code in LANGUAGES:
        names = {role: _catalog(code).get(text, text) for role, text in table.items()}
        if set(names.values()) == set(found):
            return names
    return None
