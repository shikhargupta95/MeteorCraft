"""Ground poses solved from calibrated mixed photographs and matched rotations."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import tifffile
from scipy.spatial.transform import Rotation

from meteor_align.local_scene import solve_ground
from meteor_align.project import signature
from meteor_align.scene_graph import camera_rays

SIDEREAL = 86164.0905
INTRINSICS = [500., 319.5, 239.5]


class SolveGroundTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        # Terrain orientations of three exposures, one minute apart.
        self.truth = [Rotation.from_euler("yx", [yaw, 3], degrees=True).as_matrix() for yaw in (0, 12, 25)]

    def photo(self, index, role="mixed", calibrated=True, camera="Cam", size=(480, 640), timed=True):
        path = self.folder / f"{index}.tif"
        meta = dict(capture_time=f"2026:12:14 01:0{index}:00" if timed else "unknown", camera=camera, focal_mm="20")
        tifffile.imwrite(path, np.zeros(size, np.uint8), description=json.dumps(meta))
        item = dict(id=f"s{index}", path=str(path), content_role=role)
        if calibrated:
            earth = Rotation.from_rotvec([0, 0, 2 * np.pi * 60 * index / SIDEREAL]).as_matrix()
            item["astrometry"] = dict(image_signature=signature(path), payload=dict(
                frame_pose=dict(icrs_to_camera=(self.truth[index] @ earth.T).tolist())))
        return item

    def edge(self, i, j):
        rotation = self.truth[j] @ self.truth[i].T
        points = np.array([[100., 100], [500, 120], [300, 400]])
        moved = camera_rays(points, INTRINSICS) @ rotation.T
        other = np.c_[INTRINSICS[1] + 500 * moved[:, 0] / moved[:, 2], INTRINSICS[2] - 500 * moved[:, 1] / moved[:, 2]]
        return dict(source=i, target=j, source_id=f"s{i}", target_id=f"s{j}", rotation=rotation.tolist(),
                    check_a=points.tolist(), check_b=other.tolist())

    def solve(self, items, edges):
        return solve_ground(dict(sources=items), dict(edges=edges, intrinsics=INTRINSICS), None)

    def test_uncalibrated_frames_are_placed_through_matched_rotations(self):
        items = [self.photo(0), self.photo(1), self.photo(2, calibrated=False), self.photo(3 - 3, calibrated=False)]
        items[3] = dict(items[3], id="lonely")
        result = self.solve(items, [self.edge(0, 1), self.edge(2, 1)])
        self.assertEqual(result["missing_ids"], ["lonely"])
        self.assertEqual(sorted(result["poses"]), ["s0", "s1", "s2"])
        anchor = int(result["anchor_id"][1])
        for index in range(3):
            relative = np.array(result["poses"][f"s{index}"]) @ np.array(result["poses"][result["anchor_id"]]).T
            np.testing.assert_allclose(relative, self.truth[index] @ self.truth[anchor].T, atol=2e-3)
        self.assertTrue(all(check["p95_deg"] < .1 for check in result["checks"]))

    def test_incompatible_or_uncalibrated_material_is_refused(self):
        with self.assertRaisesRegex(ValueError, "同相机"):
            self.solve([self.photo(0), self.photo(1, camera="Other")], [])
        with self.assertRaisesRegex(ValueError, "朝向参考"):
            self.solve([self.photo(0, calibrated=False), self.photo(1, role="ground")], [])
        with self.assertRaisesRegex(ValueError, "拍摄时间"):
            self.solve([self.photo(0, timed=False), self.photo(1)], [self.edge(0, 1)])


if __name__ == "__main__":
    unittest.main()
