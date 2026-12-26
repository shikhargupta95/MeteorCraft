"""A saved warp must align unseen native pixels identically across render strips."""
import json
import unittest

import numpy as np

from meteor_align.ha_local_warp import fit_local_warp, inverse_local, InsufficientCoverage


class LocalWarpTest(unittest.TestCase):
    def test_saved_grid_and_off_footprint(self):
        training = np.stack(np.meshgrid(np.arange(80, 900, 80), np.arange(80, 720, 80)),
                            axis=-1).reshape(-1, 2)
        held = training[::3] + 9
        def actual(p):
            return p + np.column_stack((8 + .008*p[:, 1], -6 + .007*p[:, 0]))
        model, metrics = fit_local_warp(lambda p: p, (1000, 800), (1100, 900),
                                        training, actual(training), held, actual(held),
                                        2.5, lambda: False)
        self.assertEqual(metrics['correction_method'], 'local')
        restored = json.loads(json.dumps(model))
        for batch in np.array_split(held, 3):
            result = np.column_stack(inverse_local(restored, *actual(batch).T))
            np.testing.assert_allclose(result, batch, atol=.001)
        self.assertEqual(inverse_local(restored, 0, 0)[0], -1)

    def test_full_source_extent_and_damaged_payload(self):
        train = np.stack(np.meshgrid(np.arange(30,180,15),np.arange(30,180,15)),
                         axis=-1).reshape(-1,2)
        held = train[::4]+3
        forward = lambda p: p+20
        model, metrics = fit_local_warp(forward,(201,201),(260,260), train,
                                        forward(train),held,forward(held),3.,lambda:False)
        edges = np.array([[0,0],[200,200],[1,198],[200,0],[0,200]])
        result = np.column_stack(inverse_local(model,*forward(edges).T))
        np.testing.assert_allclose(result,edges,atol=.001)
        self.assertEqual(metrics['correction_method'], 'coarse')
        with self.assertRaises(ValueError):
            inverse_local({**model,'shape':[999999,999999]},30,30)

    def test_small_sample(self):
        points = np.zeros((3, 2))
        with self.assertRaises(InsufficientCoverage):
            fit_local_warp(lambda p: p, (90, 80), (90, 80), points, points,
                           points, points, 3., lambda: False)


class LocalWarpGuardTest(unittest.TestCase):
    grid = np.stack(np.meshgrid(np.arange(80, 900, 80), np.arange(80, 720, 80)), axis=-1).reshape(-1, 2)

    def fit(self, a=None, b=None, aa=None, bb=None, predict=lambda p: p, cancelled=lambda: False,
            target=(1100, 900)):
        a = self.grid if a is None else a
        aa = self.grid[::3] + 9 if aa is None else aa
        return fit_local_warp(predict, (1000, 800), target, a, a if b is None else b, aa,
                              aa if bb is None else bb, 2.5, cancelled)

    def test_weak_or_contaminated_evidence_is_refused(self):
        with self.assertRaises(InterruptedError):
            self.fit(cancelled=lambda: True)
        with self.assertRaisesRegex(InsufficientCoverage, '不足'):
            self.fit(a=self.grid[:10])
        line = np.column_stack((np.arange(40) * 20., np.full(40, 100.)))  # no area at all
        with self.assertRaisesRegex(InsufficientCoverage, '空间覆盖'):
            self.fit(a=line)
        with self.assertRaisesRegex(ValueError, '重复'):
            self.fit(aa=self.grid[::3])
        with self.assertRaisesRegex(ValueError, '门槛'):
            self.fit(bb=self.grid[::3] + 200)

    def test_folded_or_off_canvas_mappings_are_refused(self):
        held = self.grid[::3] + 9
        fold = lambda p: np.column_stack((np.abs(p[:, 0] - 500), p[:, 1]))
        with self.assertRaisesRegex(ValueError, '折叠'):
            self.fit(b=fold(self.grid), bb=fold(held), predict=fold)
        away = lambda p: p + 5000
        with self.assertRaisesRegex(ValueError, '没有重叠'):
            self.fit(b=away(self.grid), bb=away(held), predict=away)
        # Training stars fit, but the held-out stars lie beyond the reference canvas.
        with self.assertRaisesRegex(ValueError, '未覆盖'):
            self.fit(target=(500, 400))

    def test_damaged_saved_grid_is_rejected(self):
        model, _ = self.fit()
        for change, message in ((dict(shape=[1, 5]), '尺寸'), (dict(grid='!!'), '损坏'),
                                (dict(shape=[model['shape'][0] + 1, model['shape'][1]]), '长度')):
            with self.assertRaisesRegex(ValueError, message):
                inverse_local(dict(model, **change), 1., 1.)


if __name__ == '__main__':
    unittest.main()
