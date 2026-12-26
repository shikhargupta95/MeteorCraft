"""Ticking one meteor re-renders only that meteor, and the preview equals a full render."""
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import tifffile
from PIL import Image, ImageCms

from meteor_align import stitch_meteor_layer as layers
from meteor_align.project import binding, signature
from meteor_align.target_sky import reviewed_mask
from tests.tempcache import cache_root


class IncrementalCompositeTest(unittest.TestCase):
    def test_cached_toggles_equal_full_renders(self):
        with TemporaryDirectory(dir=cache_root()) as folder:
            out = Path(folder).resolve()
            target, pto = out/"base.tif", out/"geometry.pto"
            profile = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
            tifffile.imwrite(target, np.full((96, 96, 3), 18000, np.uint16), photometric="rgb", iccprofile=profile)
            pto.write_text("test", encoding="utf8")
            stamp = signature(pto)
            chart = dict(size=[96, 96], center=[47.5, 47.5], scale=60, kind=0)
            camera = dict(size=[96, 96], focal=60, params=[0]*8, kind="rectilinear", orientation=np.eye(3).tolist())
            record = dict(image=str(target), image_signature=signature(target), flavor="desktop_stitch",
                          size=[96, 96], stitch_geometry={"pto": stamp})
            sources = []
            # Two photos whose trails cross, and a third one far from both.
            for name, rows, columns, value in (("flat", (46, 50), (20, 76), 48000),
                                               ("tall", (20, 76), (46, 50), 40000),
                                               ("far", (8, 11), (8, 40), 52000)):
                photo = np.full((96, 96, 3), 22000, np.uint16)
                photo[rows[0]:rows[1], columns[0]:columns[1]] = value
                path = out/f"{name}.tif"
                tifffile.imwrite(path, photo, photometric="rgb", iccprofile=profile)
                outline = [[columns[0]-3, rows[0]-3], [columns[1]+3, rows[0]-3],
                           [columns[1]+3, rows[1]+3], [columns[0]-3, rows[1]+3]]
                model = dict(chart=chart, camera=camera, geometry_signature=stamp,
                             candidates=[dict(id=name, source=outline, decision="accepted")])
                sources.append(dict(id=name, usage="meteor", path=str(path), binding=binding(path, target),
                                    stitch_alignment=model))
            project = dict(reference=str(target), sources=sources, meteorcraft_ui=dict(selected_reference=record))

            png = BytesIO()
            Image.fromarray(np.full((96, 96), 255, np.uint8)).save(png, format="PNG")
            project["meteorcraft_ui"]["target_sky_mask"] = reviewed_mask(record, png.getvalue())

            def render(*kept, cache=None):
                for row in sources:
                    row["stitch_alignment"]["candidates"][0]["decision"] = (
                        "accepted" if row["id"] in kept else "rejected")
                return layers.preview_composite(project, lambda: False, cache=cache)

            with patch.object(layers, "geometry", return_value=(chart, pto, [stamp])):
                full = {kept: render(*kept) for kept in (("flat", "far"), ("flat", "tall", "far"), ("tall", "far"))}
                self.assertFalse(np.array_equal(full["flat", "far"], full["flat", "tall", "far"]))
                cache = {}
                with patch.object(layers, "read_window", wraps=layers.read_window) as read:
                    np.testing.assert_array_equal(render("flat", "far", cache=cache), full["flat", "far"])
                    self.assertEqual(read.call_count, 2)
                    # Adding a meteor that crosses a kept one reads only the new photo.
                    np.testing.assert_array_equal(render("flat", "tall", "far", cache=cache),
                                                  full["flat", "tall", "far"])
                    self.assertEqual(read.call_count, 3)
                    # Removing one under an overlap, and putting it back, reads nothing.
                    np.testing.assert_array_equal(render("tall", "far", cache=cache), full["tall", "far"])
                    np.testing.assert_array_equal(render("flat", "tall", "far", cache=cache),
                                                  full["flat", "tall", "far"])
                    self.assertEqual(read.call_count, 3)


if __name__ == "__main__":
    unittest.main()
