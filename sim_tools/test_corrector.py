"""Small contract tests for the numpy-only corrector."""
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from policy.corrector import Corrector, identity_height, load_corrector
from policy.perception import Detection
from policy.kinematics import TABLE_Z


class CorrectorTest(unittest.TestCase):
    def setUp(self):
        self.det = Detection(np.array([0.7, -0.2, -0.17]), 25, 0.05, 2.0,
                             0.3, ["right"], 20)

    def test_missing_and_invalid_fall_back(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "ik" / "corrector.json"
            path.parent.mkdir()
            for contents in ("{", json.dumps({"version": 1, "skills": {
                    "tray": {"prior": {"release_xy": [1]}}}}),
                    json.dumps({"version": 1, "skills": {
                        "tray": {"prior": {"release_height": "NaN"}}}})):
                path.write_text(contents)
                self.assertEqual(load_corrector(tmp).skills, {})
            path.unlink()
            c = load_corrector(tmp)
            xy, yaw, z = c.grasp("tray", self.det)
            np.testing.assert_allclose(xy, self.det.xyz_base[:2])
            self.assertAlmostEqual(yaw, self.det.yaw)
            self.assertAlmostEqual(z, TABLE_Z + identity_height(self.det))
            xyz, tilt = c.place("tray", np.array([1., 2., 3.]))
            np.testing.assert_allclose(xyz, [1, 2, 3])
            self.assertEqual(tilt, 0)

    def test_mean_and_rank(self):
        c = Corrector({"nut": {"grasp": {
            "dx": {"kind": "mean", "value": 0.01},
            "dy": {"kind": "mean", "value": -0.02},
            "height": {"kind": "mean", "value": 0.03},
            "yaw": {"kind": "mean", "value": [1, 0]}},
            "prior": {"release_xy": [0.01, -0.02], "release_height": 0.1,
                      "release_tilt_deg": 5}}})
        xy, yaw, z = c.grasp("nut", self.det)
        np.testing.assert_allclose(xy, [0.71, -0.22])
        self.assertAlmostEqual(yaw, math.pi / 4)
        self.assertAlmostEqual(z, TABLE_Z + 0.03)
        xyz, tilt = c.place("nut", [0.5, -0.1, -0.08])
        np.testing.assert_allclose(xyz, [0.51, -0.12, 0.02])
        self.assertEqual(tilt, 5)
        self.assertIs(c.rank("nut", [self.det]), self.det)
        self.assertIsNone(c.rank("nut", []))


if __name__ == "__main__":
    unittest.main()
