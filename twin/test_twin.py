import math
import subprocess
import sys
import unittest
from time import monotonic
from unittest.mock import patch

import mujoco
import numpy as np

from policy.scripted import policy as scripted
from twin import EMPTY_GRIPPER, plan_in_twin
from twin.planner import _EmptyGrasp, _TwinArm, _initialise
from twin.rc_engine.tasks import make_env
from twin.rc_engine.tasks.fixture import FixturePose
from twin.validate import SURVEY_Q


class PolicyDispatchTest(unittest.TestCase):
    def survey(self, instruction):
        policy = scripted.ScriptedTray()
        policy.phase = "survey"
        policy.cmd = np.asarray(scripted.perception.SURVEY_Q)
        obs = {"instruction": instruction, "proprio": {"joint_pos": policy.cmd, "gripper": 1.0}, "images": {"wrist": ""}}
        return policy, obs

    def test_tray_landmark_does_not_override_fixture_destination(self):
        policy, obs = self.survey(
            "Insert the bolt nearer the tray into the hole that matches its size, "
            "then seat the nut in the hex pocket that matches its size."
        )
        with patch.object(scripted, "_rgb"), patch.object(scripted.perception, "detect_parts", return_value=[]), \
                patch.object(policy, "_plan_pick") as pick:
            policy._step(obs)
        pick.assert_not_called()
        self.assertEqual(policy.phase, "done")

    def test_tray_destination_still_uses_tray_policy(self):
        policy, obs = self.survey("Place the bolt in the tray.")
        with patch.object(scripted, "_rgb"), patch.object(scripted.perception, "detect_parts", return_value=[]), \
                patch.object(scripted, "choose_target", return_value={}), patch.object(policy, "_plan_pick", return_value=True):
            policy._step(obs)
        self.assertEqual(policy.phase, "check")

    def test_standing_tray_goal_dispatch_by_size(self):
        for length, size, kind, pose, accepts, expected in (
            (0.067, 16, "bolt", "standing", True, "short"),
            (0.075, 16, "bolt", "standing", True, "short"),
            (0.076, 16, "bolt", "standing", True, "short"),
            (0.067, 16, "bolt", "standing", False, "tray"),
            (0.067, 16, "bolt", None, True, "tray"),
            (0.067, 24, "nut", "standing", True, "tray"),
            (0.075, 24, "bolt", "standing", True, "short"),
            (0.089, 24, "bolt", "standing", True, "short"),
            (0.089, 24, "bolt", "standing", False, "seat"),
            (0.115, 30, "bolt", "standing", True, "seat"),
            (0.067, None, "bolt", "standing", True, "tray"),
        ):
            with self.subTest(length=length, size=size, kind=kind, pose=pose, accepts=accepts):
                policy, obs = self.survey("Place the part in the tray.")
                policy.measured = []
                goal = {"part": {"xy": (0.6, -0.4), "length": length}, "seat": "tray",
                        "kind": kind, "pose": pose, "size": size}
                with patch.object(scripted, "_rgb"), patch.object(scripted.planner, "plan_goals", return_value=[goal]), \
                        patch.object(policy, "_wide_look", return_value=False), \
                        patch.object(policy, "_goal_copy", return_value=[goal]), \
                        patch.object(scripted.skill_hole, "run_tray_standing", return_value=accepts) as short, \
                        patch.object(policy, "_plan_seat") as seat, \
                        patch.object(policy, "_plan_pick", return_value=True) as tray, \
                        patch.object(policy, "_fmt"):
                    policy._step(obs)
                self.assertEqual(short.called, expected == "short" or not accepts)
                self.assertEqual(seat.called, expected == "seat")
                self.assertEqual(tray.called, expected == "tray")
                if short.called:
                    short.assert_called_once()
                    self.assertIs(short.call_args.args[1], goal)

    def test_manifest_policy_loads_without_mujoco(self):
        subprocess.run(
            [sys.executable, "-c", """
import importlib, json, sys
sys.modules["mujoco"] = None
with open("manifest.json") as manifest:
    module_name, class_name = json.load(manifest)["entry_point"].split(":")
module = importlib.import_module(module_name)
getattr(module, class_name)().load()
assert "twin" not in sys.modules
"""],
            check=True,
        )

    def test_policy_loads_with_malformed_twin_fixture_spec(self):
        subprocess.run(
            [sys.executable, "-c", """
from pathlib import Path
from unittest.mock import patch

read_text = Path.read_text
malformed_spec_read = False

def read_with_bad_fixture_spec(path, *args, **kwargs):
    global malformed_spec_read
    if path.name == "fixture_v3.json":
        malformed_spec_read = True
        return "{invalid JSON"
    return read_text(path, *args, **kwargs)

with patch.object(Path, "read_text", read_with_bad_fixture_spec):
    from policy.scripted import policy
    policy.ScriptedTray().load()
assert not malformed_spec_read
"""],
            check=True,
        )


class TwinTest(unittest.TestCase):
    def setUp(self):
        self.env = make_env("bolt_to_tray")
        self.addCleanup(self.env.close)

    def test_reconstructs_fixture_and_standing_bolt(self):
        env = self.env
        fixture = FixturePose(0.61, 0.015, -1.63)
        xy = np.array([0.70, -0.28])
        with patch.object(mujoco, "Renderer", side_effect=AssertionError("unexpected render")):
            _initialise(env, 0, fixture, [(xy, 0.3, "standing")], [], np.array(SURVEY_Q), 0.97)
        self.assertEqual(env.seats["tray"].pose, fixture)
        np.testing.assert_allclose(env.data.mocap_pos[env.fixture_mocap], (fixture.x, fixture.y, 0.0))
        np.testing.assert_allclose(env.data.mocap_quat[env.fixture_mocap], fixture.quat())
        np.testing.assert_allclose(env.target, SURVEY_Q, atol=1e-6)
        np.testing.assert_allclose(env.data.qpos[:6], SURVEY_Q, atol=0.002)
        pos, rot = env.part_pose("bolt")
        np.testing.assert_allclose(pos[:2], xy, atol=0.001)
        self.assertLess(rot[2, 0], -math.cos(math.radians(5)))

    def test_empty_close_does_not_return_lift(self):
        env = self.env
        env.reset(1)
        arm = _TwinArm(env, monotonic() + 5, 1.0)
        with self.assertRaises(_EmptyGrasp):
            arm.close_on_part()
        self.assertLessEqual(arm.last.obs.gripper, EMPTY_GRIPPER)
        self.assertEqual(arm.actions, [([0.0] * 6, 0.0)] * 12)

    def test_rejects_ambiguous_or_invalid_inputs(self):
        part = {"kind": "washer_m33", "xy": [0.70, -0.28], "yaw": 0.0, "state": "lying"}
        self.assertIsNone(plan_in_twin("bolt_to_tray", (0.61, 0.015, -1.63), [part, part], SURVEY_Q, 1.0))
        self.assertIsNone(plan_in_twin("bolt_to_tray", (0.61, 0.015, -1.63), [part], SURVEY_Q, float("nan")))

    def test_fixture_can_use_a_true_m30_decoy_model(self):
        env = make_env("bolt_and_nut_to_fixture", decoy_kind="bolt_m30x100")
        self.addCleanup(env.close)
        self.assertEqual(env.task.part("large_bolt").part.part_id, "bolt_m30x100")
        self.assertEqual({goal.part: goal.seat for goal in env.task.goals},
                         {"small_bolt": "bore_m16", "nut": "hex_m30"})


if __name__ == "__main__":
    unittest.main()
