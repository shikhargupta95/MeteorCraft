"""Original-photo control points: what is kept, what constrains the camera refinement."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from meteor_align import panorama_control_geometry as g


def camera(field='65', f=0, y=0, extra=''):
    return f'i w1000 h800 f{f} v{field} y{y} p0 r0{extra} n"a.tif"'.encode()


class PtoTest(unittest.TestCase):
    def test_control_groups_are_ordered_and_only_ordinary_points(self):
        rows = [b'i w1 h1', b'c n1 N0 x1 y2 X3 Y4 t0', b'c n0 N1 x5 y6 X7 Y8',
                b'c n0 N1 x0 y0 X0 Y0 t1', b'c n1 N1 x0 y0 X0 Y0 t0']
        groups = g.control_groups(rows)
        self.assertEqual(dict(groups), {(0, 1): [(3, 4, 1, 2), (5, 6, 7, 8)]})
        self.assertEqual(g.control_groups(g.control_rows(groups)), groups)

    def test_fields_of_view_follow_links_and_reject_bad_cameras(self):
        rows = [camera(), camera('=0'), camera('=1')]
        self.assertEqual(g._horizontal_fields_of_view(rows), [65.] * 3)
        np.testing.assert_array_equal(g.image_sizes(rows)[0], [1000, 800])
        for bad, message in (([camera(f=2)], '直线投影'), ([camera('=0')], '链接'),
                             ([camera('=5')], '链接'), ([camera('200')], '无效')):
            with self.assertRaisesRegex(ValueError, message):
                g._horizontal_fields_of_view(bad)

    def test_capture_time_reads_exif_with_subseconds(self):
        def read(exif):
            tag = None if exif is None else type('Tag', (), dict(value=exif))
            page = type('Page', (), dict(tags={} if tag is None else {'ExifTag': tag}))
            photo = type('Photo', (), dict(pages=[page], __enter__=lambda s: s, __exit__=lambda *a: None))()
            with patch.object(g.tifffile, 'TiffFile', return_value=photo):
                return g._capture_time('x')
        self.assertIsNone(read(None))
        self.assertIsNone(read(dict(DateTimeOriginal=3)))
        self.assertIsNone(read(dict(DateTimeOriginal='yesterday')))
        first = read(dict(DateTimeOriginal='2026:12:13 22:00:00', SubsecTimeOriginal='25'))
        second = read(dict(DateTimeOriginal='2026:12:13 22:01:00'))
        self.assertAlmostEqual(g._elapsed(first, second), 59.75)
        self.assertIsNone(g._elapsed(first, None))

    def test_verify_geometry_keeps_frozen_fields(self):
        with TemporaryDirectory() as temp:
            def write(name, *rows):
                path = Path(temp) / name
                path.write_bytes(b'\n'.join(rows) + b'\n')
                return path
            before = write('a.pto', camera(), camera(y=5))
            g.verify_geometry(before, write('b.pto', camera(), camera(y=5)))
            g.verify_geometry(before, write('c.pto', camera(), camera(y=9)), mobile=[False, True])
            for rows, message, mobile in (((camera(),), '照片数量', None),
                                          ((camera(), camera(y=9)), '冻结', None),
                                          ((camera(), camera('50', y=5)), '冻结', [True, True]),
                                          ((camera(), b'i w1000 h800 f0 v65 p0 r0'), '朝向', [False, True])):
                with self.assertRaisesRegex(ValueError, message):
                    g.verify_geometry(before, write('d.pto', *rows), mobile=mobile)


class SelectionTest(unittest.TestCase):
    size = np.array([1000, 800])

    def geometry(self, times=(None, None), ground=(.5, .5)):
        masks = []
        for fraction in ground:
            mask = np.ones((80, 100), np.float32)
            mask[int(80 * (1 - fraction)):] = 0
            masks.append(mask)
        return g.ControlGeometry(np.array([self.size] * 2), [65.] * 2, list(times), masks, np.array(ground))

    def points(self, rows, shift=(20, 0), count=60, seed=0):
        rng = np.random.default_rng(seed)
        left = rng.uniform([50, rows[0]], [900, rows[1]], (count, 2))
        focal = 1000 / (2 * np.tan(np.deg2rad(65) / 2))
        rays = np.c_[(left - (self.size - 1) / 2) / focal, np.ones(count)]
        a = np.arctan(shift[0] / focal)
        turn = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
        moved = rays @ turn.T
        right = moved[:, :2] / moved[:, 2:] * focal + (self.size - 1) / 2
        return np.c_[left, right].tolist()

    def test_keeps_distributed_ground_and_sky_within_limits(self):
        controls = {(0, 1): self.points((420, 760)) + self.points((20, 380), seed=1)}
        selected = self.geometry((0., 30.)).select(controls, lambda: None)[0, 1]
        rows = np.array(selected)[:, 1]
        self.assertEqual(((rows > 400).sum(), (rows < 400).sum()), (18, 6))
        # Nothing consistent (or too few) is dropped rather than guessed.
        noise = np.random.default_rng(3).uniform([50, 20], [900, 380], (30, 2))
        scattered = np.c_[noise, noise[::-1] + 200].tolist()
        self.assertEqual(self.geometry().select({(0, 1): scattered}, lambda: None), {})
        self.assertEqual(self.geometry().select({(0, 1): self.points((20, 380), count=3)}, lambda: None), {})

    def test_sky_allowance_depends_on_capture_interval(self):
        left = np.array([[0, 0, 1.]] * 4)
        limit = lambda seconds, ground, fractions=(.5, .5): g._sky_limit(seconds, ground, fractions, left, left)
        self.assertEqual([limit(None, 0), limit(None, 4)], [5, 0])
        self.assertEqual([limit(30, 0), limit(30, 9), limit(100, 0), limit(200, 0), limit(100, 9)],
                         [12, 6, 8, 5, 0])
        self.assertEqual([limit(400, 0), limit(400, 0, (.1, .9)), limit(400, 4)], [3, 0, 0])

    def test_long_interval_sky_edges_are_recovered_only_from_a_terrain_anchor(self):
        sky = self.points((20, 380))
        geometry = self.geometry((0., 1000.), (.5, 0.))
        sky_only, fresh = geometry.sky_refinement_controls({(0, 1): sky}, {}, lambda: None)
        self.assertEqual(sky_only.tolist(), [False, True])
        self.assertEqual(len(fresh[0, 1]), 4)
        for raw, seeds, times, ground in ((sky, {}, (0., 30.), (.5, 0.)),
                                          (sky, {(0, 1): sky[:4]}, (0., 1000.), (.5, 0.)),
                                          (sky, {}, (0., 1000.), (.05, 0.)),
                                          (sky[:5], {}, (0., 1000.), (.5, 0.)),
                                          (self.points((20, 80), count=8), {}, (0., 1000.), (.5, 0.))):
            geometry = self.geometry(times, ground)
            if raw is not sky and len(raw) == 8:
                raw = [[200 + i, 100 + i % 3, 220 + i, 100 + i % 3] for i in range(8)]
            self.assertEqual(geometry.sky_refinement_controls({(0, 1): raw}, seeds, lambda: None)[1], {})

    def test_refinement_rewrites_only_mobile_orientations(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            seed = folder / 'seed.pto'
            seed.write_bytes(b'\n'.join([camera(), camera(y=5), b'v y1', b'#hugin_optimizerMasterSwitch 1',
                                         b'v', b'c n0 N1 x1 y1 X1 Y1 t0']) + b'\n')
            calls = []

            class Native:
                def __init__(self):
                    self.folder = folder

                def run(self, stage, tool, flag, option, result, source):
                    calls.append(source.read_bytes().splitlines())
                    Path(result).write_bytes(camera() + b'\n' + camera(y=7) + b'\n')
            geometry = self.geometry((0., 1000.), (.5, 0.))
            result = g.refine_sky_orientation(Native(), seed, geometry, {(0, 1): self.points((20, 380))},
                                              lambda: None)
            self.assertEqual(result, folder / 'sky-fit.pto')
            self.assertEqual([r for r in calls[0] if r.startswith(b'v')], [b'v y1 p1 r1', b'v'])
            self.assertEqual(sum(r.startswith(b'c ') for r in calls[0]), 5)  # the seed's one and four recovered
            self.assertEqual(g.refine_sky_orientation(Native(), seed, geometry, {}, lambda: None), seed)

    def test_masks_and_times_are_loaded_per_photo(self):
        rows = [camera(), camera('=0')]
        mask = np.zeros((4, 4))
        mask[:2] = 1
        with patch.object(g, 'segment_probability', return_value=mask), \
             patch.object(g, '_capture_time', return_value=5.):
            messages = []
            geometry = g.load_control_geometry(rows, ['a', 'b'], lambda: None, messages.append)
        self.assertEqual(geometry.ground_fractions.tolist(), [.5, .5])
        self.assertEqual((geometry.times, len(messages)), ([5., 5.], 2))
        with patch.object(g, 'segment_probability', return_value=None), \
             self.assertRaisesRegex(ValueError, '天空概率图'):
            g.load_control_geometry(rows, ['a'], lambda: None, lambda message: None)


if __name__ == '__main__':
    unittest.main()
