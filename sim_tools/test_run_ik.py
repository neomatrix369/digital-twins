"""Oracle classification and CLI helpers, without running an environment."""
import unittest
from types import SimpleNamespace

import numpy as np

from sim_tools.ik_geometry import classify, parse_seeds


class RunIKTest(unittest.TestCase):
    def test_seed_ranges(self):
        self.assertEqual(parse_seeds("1,3-5,4"), [1, 3, 4, 5])
        for value in ("2-1", "-1", "1-2-3", ""):
            with self.assertRaises(ValueError):
                parse_seeds(value)

    def test_bolt_axis_is_body_x(self):
        part = SimpleNamespace(shape="bolt", diameter=0.016, length=0.05,
                               head_local_x=0.025, tip_x=-0.03)
        lying = np.eye(3)
        standing = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
        self.assertEqual(classify(np.zeros(3), lying, part, 0.1)[0], "lying")
        self.assertEqual(classify(np.zeros(3), standing, part, 0.1)[0], "standing")


if __name__ == "__main__":
    unittest.main()
