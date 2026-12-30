"""Portable tests for draft sky and fail-safe uncertainty."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from meteor_align import auto_target_sky as module, target_sky
from meteor_align.project import signature


def sample():
    size = (84,110)
    image = np.zeros((*size,3),np.uint8)
    image[:33] = [100,135,163]         # cobalt-gray sky
    image[33:] = [121,68,24]           # warm timber and ground
    image[37:62,38:43] = [100,135,163] # disconnected 5-pixel optical hole
    image[:,54:62] = [121,68,24]       # foreground beam divides main sky
    valid = np.ones(size,bool)
    valid[:,:4] = False
    p = np.full(size,.001,np.float32)
    p[:33] = .999
    p[:,54:62] = .001
    return image,valid,p


class TestAutoSky(unittest.TestCase):
    def test_cool_foreground_needs_corroborating_views_in_panorama(self):
        rgb, valid, p = sample()
        timber = np.all(rgb == [121, 68, 24], axis=2)
        rgb[timber] = [40, 40, 40]
        rgb[~timber] = [155, 155, 155]
        views = np.full(valid.shape, 2, np.uint8)
        matte, flags = module._separate(rgb, valid, p, p, p, views, lambda: False, radial=True)
        self.assertEqual(matte[18, 20], 255)
        self.assertEqual(matte[55, 70], 0)
        self.assertEqual((matte[48, 40], flags[48, 40]), (255, 255))
        with self.assertRaisesRegex(ValueError, "前景证据"):
            module._separate(rgb, valid, p, p, p, views-1, lambda: False, radial=True)

    def test_seeded_color_recovers_disconnected_window_and_keeps_beam(self):
        rgb, valid, p = sample()
        matte, uncertain = module._separate(rgb,valid,p,p,p,np.ones(p.shape,np.uint8),lambda:False)
        self.assertTrue((matte[44:58,39:42] == 255).all())
        self.assertTrue((uncertain[44:58,39:42] == 255).all())
        self.assertEqual(int(matte[18,58]),0)
        self.assertEqual(int(matte[15,20]),255)
        self.assertEqual(int(matte[2,2]),0)
        self.assertEqual(int(uncertain[2,2]),0)

    def test_missing_model_does_not_return_a_full_white_candidate(self):
        scratch = Path('.cache/auto-sky-tests')
        scratch.mkdir(parents=True,exist_ok=True)
        with TemporaryDirectory(dir=scratch) as directory:
            image, valid, _ = sample()
            valid[:] = True
            valid[2,2] = False
            path = Path(directory) / 'generated.tif'
            tifffile.imwrite(path,np.dstack((image,valid.astype(np.uint8)*255)),
                             photometric='rgb', extrasamples='unassalpha')
            record = dict(image=str(path),size=list(valid.shape[::-1]),image_signature=signature(path))
            with patch.object(module,'geometry',return_value=({'kind':0},None,[])), \
                    patch.object(module,'_predict',side_effect=ValueError('missing model')) as predict:
                with self.assertRaisesRegex(ValueError,'missing model'):
                    module.generate(record,lambda:False)
            predict.assert_called_once()

    def test_local_transparent_edges_are_cropped_and_inner_transparency_has_no_evidence(self):
        rgb, _, _ = sample()
        valid = np.zeros(rgb.shape[:2],bool)
        valid[8:77,10:101] = True
        valid[20:50,20:40] = False
        rgb[~valid] = 0
        posterior = np.broadcast_to(np.linspace(1.,0.,320,dtype=np.float32)[:,None],(320,320))
        def predict(sm):
            self.assertTrue((sm>0).all())
            return posterior
        with patch.object(module,'_predict',side_effect=predict):
            prob,_,_,support = module._whole(rgb.astype(np.uint16)*257,valid,lambda:False)
        np.testing.assert_array_equal(support,valid)
        self.assertEqual(float(prob[3,10]),.5)
        self.assertGreater(float(prob[8,80]),.99)
        self.assertLess(float(prob[76,80]),.01)

    def test_ground_coloured_glow_in_confident_sky_stays_sky(self):
        rgb = np.full((300,400,3), [100,135,163], np.uint8)
        rgb[200:] = [121,68,24]
        rgb[140:180,240:360] = [121,68,24]   # horizon glow the colour of the ground
        rgb[20:200,80:83] = [121,68,24]      # a pole the model cannot see
        p = np.full((300,400), .999, np.float32)
        p[200:] = .001
        valid = np.ones(p.shape, bool)
        matte, _ = module._separate(rgb,valid,p,p,p,np.ones(p.shape,np.uint8),lambda:False)
        self.assertTrue((matte[145:175,250:350] == 255).all())
        self.assertTrue((matte[60:180,81] == 0).all())

    def test_no_reliable_seeds_is_an_explicit_failure(self):
        rgb,valid,p = sample()
        with self.assertRaisesRegex(ValueError,'没有足够一致的天空'):
            module._separate(rgb,valid,p*0,p*0,p*0,np.ones(p.shape,np.uint8),lambda:False)

    def test_cancellation_is_not_returned_as_unconfirmed_success(self):
        with self.assertRaises(InterruptedError):
            module.generate({},lambda:True)

    def test_uncertainty_is_advisory_and_does_not_block_formal_output(self):
        matte = np.full((32,32),255,np.uint8)
        flags = matte.copy()
        record = dict(size=[32,32], image_signature=["adopted",1,2],stitch_geometry={"pto":["pto",3,4]})
        auto = target_sky.automatic_mask(record, matte, flags)
        candidate = {"decision":"accepted","source":[[4,4],[10,5],[10,10]]}
        row = dict(id="M1",usage="meteor",stitch_alignment={"candidates":[candidate]})
        project = dict(sources=[row],meteorcraft_ui=dict(selected_reference=record,target_sky_mask=auto))
        with patch("meteor_align.stitch_meteor_layer.projected_regions", return_value=([((3,3),(12,12))], False)):
            np.testing.assert_array_equal(target_sky.load_mask(project),matte)
            self.assertEqual([name for name, _ in target_sky.review_regions(project, flags)], ["M1"])
            np.testing.assert_array_equal(target_sky.load_mask(project,formal=True),matte)
            flags[3:12,3:12] = 0
            project["meteorcraft_ui"]["target_sky_mask"] = target_sky.automatic_mask(record,matte,flags)
            np.testing.assert_array_equal(target_sky.load_mask(project,formal=True),matte)
            project["meteorcraft_ui"]["target_sky_mask"] = auto
            candidate["decision"] = "rejected"
            np.testing.assert_array_equal(target_sky.load_mask(project,formal=True),matte)


def blue_is_sky(rgb):
    return np.where(rgb[..., 2] > rgb[..., 0], .999, .001).astype(np.float32)


class GeneratedMaskTests(unittest.TestCase):
    """generate() on small adopted images, with the model replaced by a colour rule."""

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        yy, xx = np.mgrid[:300, :400]
        self.sky = np.hypot(xx - 200, yy - 150) < 45  # a zenith-centred sky inside a ring of ground
        self.image = np.where(self.sky[..., None], np.uint8([100, 135, 163]), np.uint8([121, 68, 24]))

    def record(self, pixels=None, name="base.tif", **options):
        path = self.folder / name
        pixels = self.image if pixels is None else pixels
        tifffile.imwrite(path, pixels, photometric="rgb", **options)
        return dict(image=str(path), size=[pixels.shape[1], pixels.shape[0]], image_signature=signature(path))

    def generate(self, record, chart, predict=blue_is_sky):
        with patch.object(module, "geometry", return_value=(chart, None, [])), \
                patch.object(module, "_predict", side_effect=predict) as model:
            return module.generate(record, lambda: False), model.call_count

    def test_centred_panorama_is_judged_from_radial_views(self):
        (matte, uncertain), calls = self.generate(self.record(), dict(kind=4, center=[200, 150]))
        self.assertEqual(calls, 16)
        self.assertEqual(int(matte[150, 200]), 255)
        self.assertEqual(int(matte[10, 10]), 0)
        self.assertGreater((matte[self.sky] == 255).mean(), .97)
        self.assertGreater((matte[~self.sky] == 0).mean(), .97)
        self.assertEqual(matte.dtype, np.uint8)
        self.assertEqual(uncertain.shape, matte.shape)

    def test_views_that_leave_the_image_are_skipped(self):
        _, calls = self.generate(self.record(), dict(kind=4, center=[200, 150]),
                                 predict=blue_is_sky)
        cut = self.image.copy()
        alpha = np.full((300, 400), 255, np.uint8)
        alpha[:, 260:] = 0
        record = self.record(np.dstack((cut, alpha)), "cut.tif", extrasamples="unassalpha")
        (matte, _), fewer = self.generate(record, dict(kind=4, center=[200, 150]))
        self.assertLess(fewer, calls)
        self.assertFalse(matte[:, 260:].any())

    def test_unusable_images_are_refused_with_a_reason(self):
        chart = dict(kind=0)
        record = self.record()
        with self.assertRaisesRegex(ValueError, "已变化"):
            self.generate(dict(record, image_signature=["stale"]), chart)
        with self.assertRaisesRegex(ValueError, "尺寸或颜色通道"):
            self.generate(dict(record, size=[1, 1]), chart)
        floats = self.record(self.image.astype(np.float32), "float.tif")
        with self.assertRaisesRegex(ValueError, "位深"):
            self.generate(floats, chart)

        def broken(_):
            raise RuntimeError("native inference failed")

        with self.assertRaisesRegex(ValueError, "无法生成天空遮罩"):
            self.generate(record, chart, predict=broken)

        def touched(rgb):
            Path(record["image"]).write_bytes(Path(record["image"]).read_bytes() + b"x")
            return blue_is_sky(rgb)

        with self.assertRaisesRegex(ValueError, "计算遮罩期间"):
            self.generate(record, chart, predict=touched)

    def test_too_little_coverage_is_refused(self):
        rgb = np.zeros((300, 400, 3), np.uint16)
        valid = np.zeros((300, 400), bool)
        valid[:4, :4] = True
        with self.assertRaisesRegex(ValueError, "覆盖太小"):
            module._whole(rgb, valid, lambda: False)
        valid = np.zeros((300, 400), bool)
        valid[[0, -1], :10] = True
        valid[:10, [0, -1]] = True
        with self.assertRaisesRegex(ValueError, "透明区域过多"):
            module._whole(rgb, valid, lambda: False)

    def test_model_output_outside_the_probability_range_is_refused(self):
        with patch.object(module.sky_segment, "_infer", return_value=np.full((320, 320), 2., np.float32)):
            with self.assertRaisesRegex(ValueError, "输出无效"):
                module._predict(np.zeros((320, 320, 3), np.uint16))

    def test_native_masks_keep_clear_pixels_clear(self):
        alpha = np.full((300, 400), 255, np.uint8)
        alpha[:, :50] = 0
        record = self.record(np.dstack((self.image, alpha)), "native.tif", extrasamples="unassalpha")
        small = np.full((150, 200), 255, np.uint8)
        matte, flags = module._native_masks(record["image"], record["size"], (small, small), lambda: False)
        self.assertEqual(matte.shape, (300, 400))
        self.assertFalse(matte[:, :50].any())
        self.assertTrue((flags[:, 50:] == 255).all())


if __name__ == '__main__':
    unittest.main(verbosity=2)
