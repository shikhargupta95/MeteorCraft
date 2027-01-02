"""OpenCL device discovery and the transform's resource handling, against fake system libraries."""
import ctypes as ct
import hashlib
import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np
from PIL import ImageCms

from meteor_align import discrete_gpu
from meteor_align import gpu_export_color as gpu
from meteor_align.discrete_gpu import Candidate


def profile(name):
    return ImageCms.ImageCmsProfile(ImageCms.createProfile(name)).tobytes()


SRGB = profile("sRGB")
CANDIDATE = Candidate(7, "Fake GPU", "1.0", "abcd")


class FakeOpenCL:
    """Stands in for OpenCL.dll. Its device 'kernel' copies the source buffer to the target."""

    def __init__(self, fail=None):
        self.fail, self.live, self.data, self.next = fail, set(), {}, 100
        self.released = []

    def __getattr__(self, name):
        action = name[2:]

        def call(*args):
            if action.startswith("Create"):
                status = args[-1]._obj
                if self.fail == action:
                    status.value = -5
                    return None
                self.next += 1
                self.live.add(self.next)
                return self.next
            if action.startswith("Release"):
                handle = args[0]
                self.live.remove(handle)
                self.released.append(action)
                return 0
            if self.fail == action:
                return -36
            if action == "EnqueueWriteBuffer":
                self.data[args[1]] = ct.string_at(args[5], args[4])
                self.source = args[1]
            if action == "EnqueueReadBuffer":
                ct.memmove(args[5], self.data[self.source], args[4])
            return 0

        setattr(self, name, call)
        return call


class TransformTests(unittest.TestCase):
    def transform(self, library):
        with patch.object(gpu.ct, "WinDLL", return_value=library):
            return gpu.OpenCLTransform(SRGB, SRGB, CANDIDATE)

    def test_runs_reuse_buffers_until_a_larger_block_arrives(self):
        library = FakeOpenCL()
        device = self.transform(library)
        setup = len(library.live)
        small = np.arange(24, dtype=np.uint16).reshape(2, 4, 3)
        np.testing.assert_array_equal(device.run(small), small)
        np.testing.assert_array_equal(device.run(small[:1]), small[:1])
        self.assertEqual(len(library.live), setup + 2)
        self.assertEqual(library.released, [])
        large = np.arange(96, dtype=np.uint16).reshape(4, 8, 3)
        np.testing.assert_array_equal(device.run(large), large)
        self.assertEqual(library.released, ["ReleaseMemObject"] * 2)
        self.assertEqual(len(library.live), setup + 2)
        device.close()
        self.assertEqual(library.live, set())

    def test_setup_failure_releases_everything_already_created(self):
        for fail in ("CreateCommandQueue", "BuildProgram", "CreateKernel", "CreateBuffer"):
            library = FakeOpenCL(fail)
            with self.subTest(fail), self.assertRaisesRegex(RuntimeError, "failed"):
                self.transform(library)
            self.assertEqual(library.live, set())

    def test_failed_enqueue_is_reported(self):
        library = FakeOpenCL()
        device = self.transform(library)
        library.__dict__.pop("clEnqueueReadBuffer", None)
        library.fail = "EnqueueReadBuffer"
        with self.assertRaisesRegex(RuntimeError, "EnqueueReadBuffer failed"):
            device.run(np.zeros((1, 1, 3), np.uint16))


class CalibrationTests(unittest.TestCase):
    def calibrate(self, result):
        device = Mock()
        device.run.side_effect = result
        with patch.object(gpu, "OpenCLTransform", return_value=device):
            report = gpu._calibrate(CANDIDATE, b"s", b"t", lambda samples, *_: samples.copy())
        device.close.assert_called_once_with()
        return report

    def test_a_device_is_verified_only_when_it_matches_the_cpu_exactly(self):
        report = self.calibrate(lambda samples: samples.copy())
        self.assertTrue(report["verified"])
        self.assertTrue(all(report[key] > 0 for key in ("setup", "cpu", "gpu")))
        self.assertEqual(self.calibrate(lambda samples: samples + 1), {"verified": False})

    def test_damaged_cache_is_recalibrated_and_an_unwritable_one_is_tolerated(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name).resolve()
        env = dict(METEOR_CACHE_ROOT=str(folder / "cache"), METEOR_CONFIG_HOME=str(folder / "config"))
        with patch.dict(os.environ, env), patch.object(gpu, "_calibrate",
                             return_value=dict(verified=True, setup=1., cpu=2., gpu=.5)) as calibrate:
            first = gpu._assessment(CANDIDATE, b"source", b"target", None)
            self.assertEqual(first["name"], "Fake GPU")
            stored = next(folder.rglob("gpu-color-calibration/" + "?" * 64 + ".json"))
            self.assertEqual(gpu._assessment(CANDIDATE, b"source", b"target", None), first)
            for broken in ("{", json.dumps(dict(verified=True, setup=0, cpu=1, gpu=1))):
                stored.write_text(broken, encoding="utf8")
                self.assertEqual(gpu._assessment(CANDIDATE, b"source", b"target", None), first)
            self.assertEqual(calibrate.call_count, 3)
            with patch.object(gpu.storage, "cache_subdirectory", side_effect=OSError("read-only")):
                self.assertTrue(gpu._assessment(CANDIDATE, b"source", b"target", None)["verified"])

    def test_broken_or_slow_devices_are_skipped_in_favour_of_the_cpu(self):
        good = dict(verified=True, setup=.1, cpu=1., gpu=.1)
        with patch.object(gpu, "discrete_devices", return_value=[CANDIDATE, CANDIDATE]), \
                patch.object(gpu, "_assessment", side_effect=[OSError("gone"), dict(good, gpu=2.)]), \
                patch.object(gpu, "OpenCLTransform") as create:
            self.assertIsNone(gpu._choose_device(10**7, b"s", b"t", None))
            create.assert_not_called()
        with patch.object(gpu, "discrete_devices", return_value=[CANDIDATE]), \
                patch.object(gpu, "_assessment", return_value=good), \
                patch.object(gpu, "OpenCLTransform", side_effect=RuntimeError("no context")):
            self.assertIsNone(gpu._choose_device(10**7, b"s", b"t", None))


class SelectionTests(unittest.TestCase):
    def setUp(self):
        for name, value in (("_device", None), ("_unavailable", False),
                            ("_SOURCE_HASH", hashlib.sha256(b"adobe").hexdigest())):
            patcher = patch.object(gpu, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        codec = Mock()
        codec.cms_version.return_value = "lcms2 2.17.0"
        patcher = patch.object(gpu, "require_codec", return_value=codec)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.cpu = Mock(return_value="cpu")

    def select(self, pixels=20_000_000, source=b"adobe", **keywords):
        return gpu.select_converter(pixels, source, SRGB, self.cpu, **keywords)

    def test_small_jobs_and_unverified_profiles_stay_on_the_cpu(self):
        self.assertIs(self.select(1_000_000), self.cpu)
        self.assertIs(self.select(source=b"other"), self.cpu)

    def test_the_chosen_device_converts_and_is_reused(self):
        device, used = Mock(), []
        device.name = "Fake GPU"
        device.run.return_value = "gpu"
        with patch.object(gpu, "_choose_device", return_value=device) as choose:
            convert = self.select(used=used.append)
            self.assertEqual([convert("a", b"adobe", SRGB), convert("b", b"adobe", SRGB)], ["gpu", "gpu"])
            self.assertEqual(choose.call_count, 1)
        self.assertEqual(used, ["Fake GPU", "Fake GPU"])
        self.assertIsNot(self.select(1_000_000), self.cpu)  # a warm device is worth smaller jobs
        gpu._shutdown()
        device.close.assert_called_once_with()

    def test_without_a_device_the_cpu_is_used_and_not_searched_again(self):
        with patch.object(gpu, "_choose_device", return_value=None) as choose:
            convert = self.select()
            self.assertEqual([convert("a", b"adobe", SRGB), convert("b", b"adobe", SRGB)], ["cpu", "cpu"])
        self.assertEqual(choose.call_count, 1)

    def test_a_device_error_falls_back_for_the_rest_of_the_session(self):
        device = Mock()
        device.run.side_effect = RuntimeError("device lost")
        with patch.object(gpu, "_choose_device", return_value=device):
            self.assertEqual(self.select()("a", b"adobe", SRGB), "cpu")
        device.close.assert_called_once_with()
        self.assertIs(self.select(), self.cpu)


class FakeDevices:
    """OpenCL.dll enumeration: one platform with the described GPU devices."""

    def __init__(self, devices, platforms=1, fail=None):
        self.devices, self.platforms, self.fail = devices, platforms, fail

        def platform_ids(count, entries, total):
            if self.fail == ("platforms" if entries is None else "platform list"):
                return -1
            if entries is None:
                total._obj.value = self.platforms
            else:
                entries[0] = 1
            return 0

        def device_ids(platform, kind, count, handles, total):
            if self.fail == ("devices" if handles is None else "device list"):
                return -1
            if handles is None:
                total._obj.value = len(self.devices)
            else:
                for index in range(len(self.devices)):
                    handles[index] = index + 1
            return 0

        def info(handle, key, size, buffer, total):
            value = self.devices[handle - 1].get(key, b"")
            if buffer is None:
                total._obj.value = len(value)
            else:
                ct.memmove(buffer, value, len(value))
            return 0

        self.clGetPlatformIDs, self.clGetDeviceIDs, self.clGetDeviceInfo = platform_ids, device_ids, info


def device(**changes):
    values = {0x106C: (1).to_bytes(4, "little"), 0x106D: b"LUID0001", 0x102B: b"RTX\0",
              0x102D: b"560.1\0", 0x106A: b"\xab\xcd"}
    values.update({int(key[1:], 16): value for key, value in changes.items()})
    return values


class DiscoveryTests(unittest.TestCase):
    def find(self, library, discrete=True):
        with patch.object(discrete_gpu.ct, "WinDLL", return_value=library), \
                patch.object(discrete_gpu, "_discrete", return_value=discrete):
            return discrete_gpu.discrete_devices()

    def test_lists_discrete_adapters_with_their_identity(self):
        found = self.find(FakeDevices([device(), device(x106A=b"")]))
        self.assertEqual([(d.handle, d.name, d.driver) for d in found], [(1, "RTX", "560.1"), (2, "RTX", "560.1")])
        self.assertEqual(found[0].identity, "abcd")
        self.assertEqual(found[1].identity, b"LUID0001".hex())  # without a UUID the LUID identifies it

    def test_skips_devices_that_cannot_be_matched(self):
        unusable = [device(x106C=(0).to_bytes(4, "little")), device(x106D=b"short"),
                    device(x102B=b""), device(x102D=b"x" * 5000)]
        self.assertEqual(self.find(FakeDevices(unusable)), [])
        self.assertEqual(self.find(FakeDevices([device()]), discrete=False), [])

    def test_enumeration_errors_give_an_empty_inventory(self):
        for fail in ("platforms", "platform list", "devices", "device list"):
            with self.subTest(fail):
                self.assertEqual(self.find(FakeDevices([device()], fail=fail)), [])
        self.assertEqual(self.find(FakeDevices([device()], platforms=0)), [])

    def adapter(self, hardware=True, integrated=False, create=0, lookup=0):
        released = []

        def factory(_, out):
            out._obj.value = 11
            return create

        def method(obj, slot, result, *arguments):
            if slot == 2:
                return lambda target: released.append(target.value) or 0
            if slot == 4:
                def by_luid(_, luid, iid, out):
                    out._obj.value = 0 if lookup < 0 else 22
                    return lookup
                return by_luid

            def get_property(_, key, size, out):
                out._obj.value = {11: hardware, 12: integrated}[key]
                return 0
            return get_property

        library = Mock()
        library.DXCoreCreateAdapterFactory = factory
        with patch.object(discrete_gpu.ct, "WinDLL", return_value=library), \
                patch.object(discrete_gpu, "_method", method):
            return bool(discrete_gpu._discrete(b"LUID0001")), released

    def test_only_hardware_adapters_that_are_not_integrated_count_and_are_released(self):
        self.assertEqual(self.adapter(), (True, [22, 11]))
        self.assertEqual(self.adapter(integrated=True), (False, [22, 11]))
        self.assertEqual(self.adapter(hardware=False), (False, [22, 11]))
        self.assertEqual(self.adapter(lookup=-1), (False, [11]))
        self.assertEqual(self.adapter(create=-1), (False, []))


class ComMethodTests(unittest.TestCase):
    def test_calls_the_vtable_slot_with_the_object_first(self):
        prototype = ct.WINFUNCTYPE(ct.c_uint32, ct.c_void_p)
        function = prototype(lambda this: 42)
        table = (ct.c_void_p * 3)(0, 0, ct.cast(function, ct.c_void_p))
        obj = ct.pointer(ct.cast(table, ct.c_void_p))
        self.assertEqual(discrete_gpu._method(obj, 2, ct.c_uint32)(obj), 42)


if __name__ == "__main__":
    unittest.main()
