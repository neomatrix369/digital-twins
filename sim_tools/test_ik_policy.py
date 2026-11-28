"""Policy planning and action-bound contracts without simulator state."""
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from policy import kinematics as kin
from policy.ik_policy import IKPolicy, PickPlan, _approach, _fixture_outward, _tip_pose
from policy.perception import Detection


def det(x, size, elong, score, z=-0.13):
    return Detection(np.array([x, -0.3, z]), 40, size, elong, 0.0,
                     ["left", "right"], score)


class IKPolicyTest(unittest.TestCase):
    def setUp(self):
        self.small = det(0.7, 0.04, 2.5, 80)
        self.large = det(0.8, 0.08, 2.5, 100)
        self.nut = det(0.9, 0.05, 1.2, 200)
        self.scene = SimpleNamespace(parts=[self.small, self.large, self.nut],
                                     fixture_xy=np.array([0.594, 0.009]),
                                     fixture_yaw=-np.pi / 2)
        self.obs = {"task_id": "bolt_and_nut_to_fixture", "instruction": "nut and smaller bolt",
                    "images": {}, "proprio": {"joint_pos": kin.HOME_Q.tolist()}}

    def test_empty_weights_and_smaller_bolt(self):
        with patch.dict(os.environ, {"RC_WEIGHTS_DIR": "/path/does/not/exist"}), \
                patch("policy.ik_policy.detect_scene", return_value=self.scene):
            policy = IKPolicy()
            policy.load()
            self.assertEqual(policy._corrector.skills, {})
            policy._plan_from_scene(self.obs)
            np.testing.assert_allclose(policy._plan.xy, self.nut.xyz_base[:2])
            self.assertEqual(policy._remaining, ["bolt_hole"])
            policy._next_plan(self.obs)
            np.testing.assert_allclose(policy._plan.xy, self.small.xyz_base[:2])

    def test_ambiguous_bolt_is_skipped(self):
        self.large.size_m = self.small.size_m
        with patch("policy.ik_policy.detect_scene", return_value=self.scene):
            policy = IKPolicy()
            policy.load()
            policy._remaining = ["bolt_hole"]
            policy._next_plan(self.obs)
            self.assertIsNone(policy._plan)

    def test_size_gap_includes_boundary(self):
        self.large.size_m = self.small.size_m / 0.8
        with patch("policy.ik_policy.detect_scene", return_value=self.scene):
            policy = IKPolicy()
            policy.load()
            policy._remaining = ["bolt_hole"]
            policy._next_plan(self.obs)
            np.testing.assert_allclose(policy._plan.xy, self.small.xyz_base[:2])

    def test_waypoint_step_limit(self):
        end = kin.HOME_Q + np.array([0.3, -0.4, 0.2, 0.1, -0.15, 0.25])
        actions = kin.waypoints(kin.HOME_Q, end)
        deltas = np.asarray([a["values"] for a in actions])
        self.assertLessEqual(np.abs(deltas).max(), kin.STEP_LIMIT + 1e-12)
        np.testing.assert_allclose(kin.HOME_Q + deltas.sum(axis=0), end)

    def test_tip_pose_uses_tilt_heading(self):
        tip = np.array([0.6, 0.1, 0.0])
        pose = _tip_pose(tip, 0.0, 30.0, 90.0)
        np.testing.assert_allclose(pose[:3, 2], [0, 0.5, -np.sqrt(3) / 2], atol=1e-12)
        np.testing.assert_allclose(pose[:3, 3] + 0.108 * pose[:3, 2], tip)

    def test_fixture_pad_clearance_and_rotation(self):
        fixture = (np.zeros(2), 0.0, (0.125, 0.115))
        pose = np.eye(4)
        pose[:3, 3] = [0.0, 0.0, kin.TABLE_Z + 0.04]
        self.assertLess(kin.pad_fixture_clearance(pose, fixture, 1.0), 0)
        pose[0, 3] = 0.2
        clearance = kin.pad_fixture_clearance(pose, fixture, 1.0)
        self.assertGreater(clearance, 0)
        rotation = kin._rz(np.pi / 3)
        rotated = rotation @ pose
        rotated_fixture = (np.zeros(2), np.pi / 3, fixture[2])
        self.assertAlmostEqual(kin.pad_fixture_clearance(rotated, rotated_fixture, 1.0),
                               clearance)

    def test_opening_sweep_detects_intermediate_collision(self):
        fixture = (np.zeros(2), 0.0, (0.01, 0.01))
        pose = np.eye(4)
        pose[:3, 3] = [0.0, 0.04, kin.TABLE_Z + 0.04]
        self.assertGreater(kin.pad_fixture_clearance(pose, fixture, 0.0), 0)
        self.assertGreater(kin.pad_fixture_clearance(pose, fixture, 1.0), 0)
        self.assertLess(kin.pad_fixture_clearance(pose, fixture, np.linspace(0, 1, 15)), 0)

    def test_bolt_uses_open_side_without_changing_prior(self):
        fixture = (np.zeros(2), 0.0, (0.125, 0.115))
        plan = PickPlan(np.array([0.14, 0.0]), 0.0, kin.TABLE_Z + 0.03,
                        np.array([0.0, 0.0, 0.0]), fixture=fixture,
                        skill="bolt_hole", grasp_tilt=42.7, grasp_heading=0.0,
                        approach_height=0.0101)
        self.assertLessEqual(_approach(plan.yaw, plan.grasp_tilt, plan.grasp_heading)[:2]
                             @ _fixture_outward(plan.xy, fixture), 0)
        self.assertAlmostEqual(plan.yaw % np.pi, 0)
        self.assertEqual(plan.grasp_tilt, 42.7)
        self.assertEqual(plan.approach_height, 0.0101)

    def test_grasp_height_clamps_only_below_safe_table_height(self):
        for height, expected, clamped in (
                (kin.TABLE_Z - 0.02, kin.TABLE_Z + 0.002, True),
                (kin.TABLE_Z + 0.002, kin.TABLE_Z + 0.002, False),
                (kin.TABLE_Z + 0.02, kin.TABLE_Z + 0.02, False)):
            with self.subTest(height=height):
                plan = PickPlan(np.zeros(2), 0.0, height, np.zeros(3))
                self.assertAlmostEqual(plan.tip_z, expected)
                self.assertEqual(plan.tip_z_clamped, clamped)

    def test_thin_close_never_targets_below_safe_table_height(self):
        plan = PickPlan(np.zeros(2), 0.0, kin.TABLE_Z + 0.002, np.zeros(3), thin=True)
        plan.phase = "close"
        actions = [{"values": [0.] * 6, "gripper": 0.0}]
        with patch.object(plan, "_move", return_value=(actions, np.zeros(6))) as move:
            plan.next_segment(np.zeros(6), 0.7)
            pose = move.call_args.args[1]
            self.assertGreaterEqual(pose[2, 3] - 0.108, kin.TABLE_Z + 0.002 - 1e-12)
            self.assertTrue(plan.close_tip_z_clamped)

    def test_waypoint_sweep_rejects_intermediate_pad_collision(self):
        fixture = (np.zeros(2), 0.0, (0.01, 0.01))
        plan = PickPlan(np.array([0.0, 0.0]), 0.0, kin.TABLE_Z + 0.03,
                        np.zeros(3), fixture=fixture, skill="nut")
        plan._current_gripper = plan._command_gripper = 0.0
        target = np.array([2., 0, 0, 0, 0, 0])
        def fake_fk(q):
            pose = np.eye(4)
            pose[:3, 3] = [0.1 * q[0] - 0.1, 0, kin.TABLE_Z + 0.04]
            return pose
        actions = [{"values": [1., 0, 0, 0, 0, 0], "gripper": 0.0}] * 2
        with patch("policy.kinematics.ik", return_value=target), \
                patch("policy.kinematics.fk_gripper", side_effect=fake_fk), \
                patch("policy.kinematics.waypoints", return_value=actions):
            self.assertIsNone(plan._move(np.zeros(6), np.eye(4), gripper=0.0))

    def test_opening_checks_actual_and_commanded_pose(self):
        fixture = (np.zeros(2), 0.0, (0.01, 0.01))
        plan = PickPlan(np.zeros(2), 0.0, kin.TABLE_Z + 0.03, np.zeros(3),
                        fixture=fixture, skill="nut")
        plan._current_gripper = plan._command_gripper = 0.0
        plan._actual_q = np.array([1., 0, 0, 0, 0, 0])
        def fake_fk(q):
            pose = np.eye(4)
            pose[:3, 3] = [0.1 * (1 - q[0]), 0, kin.TABLE_Z + 0.04]
            return pose
        with patch("policy.kinematics.fk_gripper", side_effect=fake_fk):
            self.assertFalse(plan._opening_safe(np.zeros(6), 0.0))
            self.assertLess(plan.failure_detail["pad_clearance_m"], 0)

    def test_fixture_plan_waits_or_stops_for_tracking_error(self):
        fixture = (np.zeros(2), 0.0, (0.125, 0.115))
        policy = IKPolicy()
        policy.load()
        policy._ep = "ep"
        policy._q_tgt = np.zeros(6)
        policy._plan = PickPlan(np.zeros(2), 0.0, kin.TABLE_Z + 0.03, np.zeros(3),
                                fixture=fixture, skill="bolt_hole")
        obs = {"episode_id": "ep", "step": 1,
               "proprio": {"joint_pos": [0.01, 0, 0, 0, 0, 0], "gripper": 1.0}}
        def fake_fk(q):
            pose = np.eye(4)
            pose[0, 3] = q[0]
            return pose
        with patch("policy.kinematics.fk_gripper", side_effect=fake_fk):
            action = policy.act(obs)
            self.assertEqual(action["actions"][0]["values"], [0.0] * 6)
            self.assertEqual(policy._active_phase, "settle_open")
            self.assertIsNone(policy._fail)
            policy._settle_count = 40
            policy.act(obs)
            self.assertEqual(policy._fail, "tracking_timeout")

    def test_fixture_ik_rejects_pi_orientation_error(self):
        desired = np.eye(4)
        desired[:3, :3] = np.diag([1., -1., -1.])
        fixture = (np.zeros(2), 0.0, (0.01, 0.01))
        with patch("policy.kinematics.fk_gripper", return_value=np.eye(4)), \
                patch("policy.kinematics.capsule_clearance", return_value=1.0):
            self.assertIsNone(kin.ik(kin.HOME_Q, desired, fixture=fixture))

    def test_nut_lifts_without_waiting_on_contact_deflection(self):
        fixture = (np.zeros(2), 0.0, (0.125, 0.115))
        policy = IKPolicy()
        policy.load()
        policy._ep = "ep"
        policy._q_tgt = np.zeros(6)
        policy._plan = PickPlan(np.zeros(2), 0.0, kin.TABLE_Z + 0.03, np.zeros(3),
                                fixture=fixture, skill="nut")
        policy._plan.phase = "lift"
        obs = {"episode_id": "ep", "step": 1,
               "proprio": {"joint_pos": [0.01, 0, 0, 0, 0, 0], "gripper": 1.0}}
        def fake_fill(_):
            policy._queue.append({"values": [0.01, 0, 0, 0, 0, 0], "gripper": 1.0})
        with patch.object(policy, "_fill_queue", side_effect=fake_fill):
            action = policy.act(obs)
            self.assertEqual(action["actions"][0]["values"][0], 0.01)


class HiddenTaskSafetyTest(unittest.TestCase):
    """Hidden tasks arrive as task_id "1".."4" with unseen phrasings: act() must answer with valid,
    in-bounds actions (hold when no skill or part matches) and never raise. Uses the organisers' real
    step-0 sample observation (scripts/sample_obs) through the real perception path."""

    def obs(self, task_id, instruction, step=0):
        import sys
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
        from selftest import sample_observation
        o = sample_observation(step=step, episode_id=f"hidden-{task_id}-{instruction[:8]}")
        o.update(task_id=task_id, instruction=instruction)
        return o

    def check(self, out):
        self.assertEqual(out["type"], "action_chunk")
        self.assertTrue(1 <= len(out["actions"]) <= 16)
        for a in out["actions"]:
            self.assertEqual(len(a["values"]), 6)
            self.assertTrue(all(abs(v) <= kin.STEP_LIMIT + 1e-9 for v in a["values"]))
            self.assertTrue(0.0 <= a["gripper"] <= 1.0)

    def test_unknown_tasks_hold_or_act_without_raising(self):
        with patch.dict(os.environ, {"RC_WEIGHTS_DIR": "/path/does/not/exist"}):
            policy = IKPolicy()
            policy.load()
            for task_id, text in [("1", "Stack the washer on the largest bolt."),
                                  ("2", "Put the M36 nut in the matching pocket."),
                                  ("3", "Place the smallest washer into the tray."),
                                  ("4", "")]:
                for step in range(3):
                    self.check(policy.act(self.obs(task_id, text, step)))
            o = self.obs("1", "Stack the washer on the largest bolt.")
            o["images"] = {}
            self.check(policy.act(o))


if __name__ == "__main__":
    unittest.main()
