"""Scripted pick-and-place policy: classical perception + IK (no weights needed).

act() runs a per-episode state machine: PERCEIVE (step 0) -> PRE-GRASP -> DESCEND ->
CLOSE -> LIFT -> MOVE over the tray -> LOWER -> OPEN -> RETREAT -> HOLD. Motions are
joint-space waypoints from DLS IK, interpolated so each 20 Hz step moves <= 0.05 rad,
returned as action_chunks of <= 16.

The planner (PickPlan) is shared with sim_tools/run_ik.py, which can feed it oracle
ground truth instead of perception.
"""
from __future__ import annotations

import base64
import io
import math
import os
from typing import Any

import cv2
import numpy as np
from PIL import Image

from rc_sdk.policy import Policy

from . import kinematics as kin
from .corrector import load_corrector
from .perception import Detection, FIXTURE_HALF, detect_scene, seat_targets

TABLE_Z = kin.TABLE_Z
TIP_OFFSET = 0.108      # lowest open-gripper point below the gripperframe site along
                        # approach +z (measured: pads touch the table at site z=-0.079)
DOWN = np.array([0.0, 0.0, -1.0])
MAX_STEPS_EP = 1150     # leave margin under the 1200-step budget

# Expected part sizes (m) for instruction matching — bolt_m30x100, washer_m33 OD60,
# nut_m12..m24 clutter. Used only to pick WHICH detection the instruction means.
EXPECTED_MAJOR = {"bolt": 0.100, "washer": 0.060}


def _img(payload) -> np.ndarray:
    if isinstance(payload, np.ndarray):
        return payload
    with Image.open(io.BytesIO(base64.b64decode(payload))) as im:
        return np.asarray(im.convert("RGB"))


def _grip_dir(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw), math.sin(yaw), 0.0])


def _approach(yaw: float, tilt_deg: float, heading_deg: float = 0.0) -> np.ndarray:
    tilt = math.radians(tilt_deg)
    heading = yaw + math.radians(heading_deg)
    return np.array([math.sin(tilt) * math.cos(heading),
                     math.sin(tilt) * math.sin(heading), -math.cos(tilt)])


def _tip_pose(tip: np.ndarray, yaw: float, tilt: float, heading: float = 0.0) -> np.ndarray:
    approach = _approach(yaw, tilt, heading)
    return kin.target_pose(np.asarray(tip, float) - TIP_OFFSET * approach,
                           approach, _grip_dir(yaw))


def _fixture_outward(xy: np.ndarray, fixture: tuple) -> np.ndarray:
    centre, yaw, half = fixture
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s], [s, c]])
    local = rot.T @ (np.asarray(xy) - centre)
    index = int(np.argmin(np.abs(np.abs(local) - np.asarray(half))))
    normal = np.zeros(2)
    normal[index] = 1.0 if local[index] >= 0 else -1.0
    return rot @ normal


class PickPlan:
    """One pick-and-place: turns an explicit grasp target into a queue of joint_delta
    actions. `tip_z` is the fingertip's absolute z at the bottom of the descent;
    `grip_yaw` orients the finger opening across the part's major axis."""

    def __init__(self, xy: np.ndarray, grip_yaw: float, tip_z: float,
                 tray: np.ndarray, thin: bool = False, tray_yaw: float = 0.0,
                 release_xyz: np.ndarray | None = None, grasp_tilt: float = 0.0,
                 release_tilt: float = 0.0, approach_height: float = 0.10,
                 close_grip: float = 0.0, grasp_heading: float = 0.0,
                 release_heading: float = 0.0, fixture: tuple | None = None,
                 skill: str = "tray") -> None:
        self.xy = np.asarray(xy, float)
        self.yaw = float(grip_yaw)
        self.tip_z = max(float(tip_z), TABLE_Z + 0.002)
        self.tip_z_clamped = self.tip_z > float(tip_z)
        if self.tip_z_clamped:
            print(f"[rc] grasp height clamped from {float(tip_z):.4f} to {self.tip_z:.4f}", flush=True)
        self.close_tip_z_clamped = False
        self.tray = np.asarray(tray, float)
        self.thin = thin
        self.dgrip = 0.70
        self.tray_yaw = float(tray_yaw)
        self.release_xyz = None if release_xyz is None else np.asarray(release_xyz, float)
        self.grasp_tilt = float(grasp_tilt)
        self.release_tilt = float(release_tilt)
        self.grasp_heading = float(grasp_heading)
        self.release_heading = float(release_heading)
        self.approach_height = float(approach_height)
        self.close_grip = float(np.clip(close_grip, 0, 1))
        self.fixture = fixture
        self.skill = skill
        self._current_gripper = 1.0
        self._command_gripper = 1.0
        self._actual_q = None
        self.failure_detail = None
        self._working_phase = "open"
        if skill == "bolt_hole" and fixture is not None:
            direction = _approach(self.yaw, self.grasp_tilt, self.grasp_heading)[:2]
            if direction @ _fixture_outward(self.xy, fixture) > 0:
                self.yaw += math.pi
        self.phase = "open"
        self.done = False

    def _move(self, q_seed: np.ndarray, T_des: np.ndarray, speed: float = kin.STEP_LIMIT,
              gripper: float = 1.0) -> tuple[list[dict], np.ndarray] | None:
        target_clearance = (None if self.fixture is None else
                            kin.pad_fixture_clearance(T_des, self.fixture, gripper))
        rejected_paths = []
        attempts = []
        if (self.fixture is not None and self._actual_q is not None and
                not self._opening_safe(self._actual_q, gripper)):
            return None
        for flip in (0.0, math.pi):
            T = T_des.copy()
            T[:3, :3] = T_des[:3, :3] @ kin._rz(flip)[:3, :3]
            diagnostic = {}
            q = kin.ik(q_seed, T, fixture=self.fixture, opening=gripper,
                       diagnostics=diagnostic)
            attempts.append(diagnostic)
            if q is not None:
                actions = kin.waypoints(q_seed, q, speed, gripper)
                if self.fixture is not None:
                    openings = self._opening_range(gripper)
                    point = q_seed.copy()
                    safe = True
                    minimum = math.inf
                    for action in actions:
                        point += action["values"]
                        pose = kin.fk_gripper(point)
                        clearance = kin.pad_fixture_clearance(pose, self.fixture, openings)
                        minimum = min(minimum, clearance)
                        if clearance < 0:
                            safe = False
                    if not safe:
                        rejected_paths.append(float(minimum))
                        continue
                return actions, q
        self.failure_detail = {"phase": self._working_phase,
                               "target_pad_clearance_m": target_clearance,
                               "rejected_path_clearances_m": rejected_paths,
                               "ik_attempts": attempts,
                               "grasp_tilt_deg": self.grasp_tilt,
                               "release_tilt_deg": self.release_tilt}
        return None

    def _opening_range(self, target: float) -> np.ndarray:
        values = (self._current_gripper, self._command_gripper, target)
        return np.linspace(min(values), max(values), 15)

    def _opening_safe(self, q: np.ndarray, target: float) -> bool:
        if self.fixture is None:
            return True
        poses = [q] if self._actual_q is None else [q, self._actual_q]
        clearance = min(kin.pad_fixture_clearance(kin.fk_gripper(joints), self.fixture,
                                                  self._opening_range(target)) for joints in poses)
        if clearance < 0:
            self.failure_detail = {"phase": self._working_phase, "pad_clearance_m": clearance,
                                   "grasp_tilt_deg": self.grasp_tilt,
                                   "release_tilt_deg": self.release_tilt}
            return False
        return True

    def next_segment(self, q_cur: np.ndarray, gripper: float, actual_gripper: float | None = None,
                     actual_q: np.ndarray | None = None
                     ) -> tuple[list[dict], np.ndarray, float] | None:
        """Actions for the current phase: (actions, new q_target, new gripper) or None on
        IK failure. Each call advances self.phase."""
        gd = _grip_dir(self.yaw)
        self._command_gripper = gripper
        self._current_gripper = gripper if actual_gripper is None else float(np.clip(actual_gripper, 0, 1))
        self._actual_q = q_cur if actual_q is None else np.asarray(actual_q, float)
        p = self.phase
        self._working_phase = p
        self.phase = {"open": "approach" if self.skill == "bolt_hole" else "pregrasp",
                      "approach": "pregrasp", "pregrasp": "descend", "descend": "close",
                      "close": "lift", "lift": "move", "move": "lower",
                      "lower": "open_drop", "open_drop": "retreat",
                      "retreat": "done"}.get(p, "done")
        if p == "open":
            # Fingers open before descending (a washer gets ~62 mm: the pads
            # closing from full-open swing ~15 mm over the rim and miss it).
            g = self.dgrip if self.thin else 1.0
            if not self._opening_safe(q_cur, g):
                return None
            out = ([{"values": [0.0] * 6, "gripper": g}] * 15, q_cur)
        elif p == "approach":
            pos = np.array([self.xy[0], self.xy[1],
                            self.tip_z + max(0.05, self.approach_height)])
            out = self._move(q_cur, _tip_pose(pos, self.yaw, self.grasp_tilt,
                                              self.grasp_heading), gripper=1.0)
        elif p == "pregrasp":
            pos = np.array([self.xy[0], self.xy[1], self.tip_z + self.approach_height])
            out = self._move(q_cur, _tip_pose(pos, self.yaw, self.grasp_tilt, self.grasp_heading),
                             speed=0.005 if self.skill == "bolt_hole" else kin.STEP_LIMIT,
                             gripper=self.dgrip if self.thin else 1.0)
        elif p == "descend":
            pos = np.array([self.xy[0], self.xy[1], self.tip_z])
            out = self._move(q_cur, _tip_pose(pos, self.yaw, self.grasp_tilt, self.grasp_heading),
                             0.005 if self.skill == "bolt_hole" else 0.02,
                             self.dgrip if self.thin else 1.0)
        elif p == "close":
            # Squeeze shut and dwell: the gripper motor needs ~0.5 s to travel.
            # Thin parts (washers): stop at rim contact; a flat ring squeezed to
            # full close on the table squirts out sideways.
            if self.thin:
                # Close while pushing down a few mm: tips ride down the rim/table
                # edge to pinch height. More than ~5 mm jams the tips into the
                # table and the motor stalls.
                close_tip_z = max(self.tip_z - 0.004, TABLE_Z + 0.002)
                self.close_tip_z_clamped = close_tip_z > self.tip_z - 0.004
                if self.close_tip_z_clamped:
                    print(f"[rc] close height clamped from {self.tip_z - 0.004:.4f} "
                          f"to {close_tip_z:.4f}", flush=True)
                pos = np.array([self.xy[0], self.xy[1], close_tip_z + TIP_OFFSET])
                mv = self._move(q_cur, kin.target_pose(pos, DOWN, gd), 0.02, 0.0)
                if mv is not None:
                    acts, q2 = mv
                    ramp = np.linspace(self.dgrip, 0.0, len(acts))
                    for a, g in zip(acts, ramp):
                        a["gripper"] = float(g)
                    acts += [{"values": [0.0] * 6, "gripper": 0.0}] * 30
                    out = (acts, q2)
                else:
                    out = ([{"values": [0.0] * 6, "gripper": 0.0}] * 25, q_cur)
            else:
                if not self._opening_safe(q_cur, self.close_grip):
                    return None
                out = ([{"values": [0.0] * 6, "gripper": self.close_grip}] * 25, q_cur)
        elif p == "lift":
            # Transit high: the path to the tray crosses the fixture block (top at
            # -0.072) and a carried bolt hangs ~10 cm below the fingertips. A washer
            # rim-pinched on the table pops out if squeezed: lift slowly at constant
            # rim contact so it settles onto the pad tips instead.
            pos = np.array([self.xy[0], self.xy[1], TABLE_Z + 0.26])
            out = self._move(q_cur, _tip_pose(pos, self.yaw, self.grasp_tilt, self.grasp_heading),
                             gripper=self.close_grip)
        elif p == "move":
            dest = self.tray if self.release_xyz is None else self.release_xyz
            pos = np.array([dest[0], dest[1], max(TABLE_Z + 0.26, dest[2] + 0.05)])
            yaw = self.yaw if self.release_xyz is None else self.tray_yaw
            out = self._move(q_cur, _tip_pose(pos, yaw, self.release_tilt, self.release_heading),
                             gripper=self.close_grip)
        elif p == "lower":
            # Pads separate along the tray's SHORT axis and hover above its wall
            # tops (22 mm): the carried part then lies/hangs along the long axis —
            # the only way a 100 mm bolt fits the recess flat. A part held at the
            # pad tips slides out toward the robot on release: aim the drop point
            # ~50 mm toward the tray's back (+x local) to compensate.
            if self.release_xyz is None:
                drop = self.tray[:2] + 0.05 * _grip_dir(self.tray_yaw)[:2]
                pos = np.array([drop[0], drop[1], self.tray[2] + 0.03])
                # The legacy tray plan separates pads along fixture-local +x.
                out = self._move(q_cur, _tip_pose(pos, self.tray_yaw, 0),
                                 0.02, self.close_grip)
            else:
                out = self._move(q_cur, _tip_pose(self.release_xyz, self.tray_yaw,
                                                  self.release_tilt, self.release_heading),
                                 0.02, self.close_grip)
        elif p == "open_drop":
            # Open in place at hover height: the part falls ~2 cm into the recess
            # along the tray's long axis.
            if not self._opening_safe(q_cur, 1.0):
                return None
            out = ([{"values": [0.0] * 6, "gripper": 0.5}] * 8
                   + [{"values": [0.0] * 6, "gripper": 1.0}] * 15, q_cur)
        elif p == "retreat":
            dest = self.tray if self.release_xyz is None else self.release_xyz
            pos = np.array([dest[0], dest[1], max(TABLE_Z + 0.26, dest[2] + 0.05)])
            yaw = self.yaw if self.release_xyz is None else self.tray_yaw
            out = self._move(q_cur, _tip_pose(pos, yaw, self.release_tilt, self.release_heading), gripper=1.0)
        else:
            self.done = True
            out = ([{"values": [0.0] * 6, "gripper": 1.0}], q_cur)
        if out is None:
            return None
        acts, q_new = out
        g = gripper
        for a in acts:
            if a["gripper"] is not None:
                g = a["gripper"]
        return acts, q_new, g


class IKPolicy(Policy):
    """rc_sdk policy: one PickPlan per episode, driven by detect_scene + seat_targets."""

    def load(self) -> None:
        self._ep = None          # episode_id of the active plan
        self._step = -1
        self._corrector = load_corrector(os.environ.get("RC_WEIGHTS_DIR") or "/nonexistent")
        self._reset(None)
        print("[rc] IKPolicy ready", flush=True)

    def _reset(self, episode_id) -> None:
        self._ep = episode_id
        self._q_tgt = kin.HOME_Q.copy()
        self._grip = 1.0
        self._queue: list[dict] = []
        self._plan: PickPlan | None = None
        self._scene = None
        self._fail: str | None = None
        self._hold_steps = 0
        self._grip_wait = 0
        self._settle_count = 0
        self._remaining: list[str] = []
        self._grasp_clamps = 0
        self._close_clamps = 0
        self._active_phase = "hold"
        self._active_skill = ""

    # ------------------------------------------------------------ perception -> plan

    def _pick_target(self, instruction: str, parts: list[Detection]) -> Detection | None:
        text = instruction.lower()
        want = "washer" if "washer" in text else ("bolt" if "bolt" in text else None)
        if want is None or not parts:
            return None
        cands = []
        for d in parts:
            nv = max(1, len(d.views))
            if want == "bolt":
                # Biggest plausible bolt wins: size * elongation favours the lying
                # shaft and the standing-bolt blob over small single-view speckles.
                score = d.size_m * d.elongation * nv
            else:  # washer: the big flat round part
                score = d.size_m * nv if (d.elongation <= 1.8 and d.size_m > 0.04) else 0.0
            cands.append((score, d))
        cands.sort(key=lambda t: -t[0])
        return cands[0][1] if cands and cands[0][0] > 0 else None

    def _plan_from_scene(self, obs: dict) -> None:
        text = obs.get("instruction", "").lower()
        task = obs.get("task_id", "").lower()
        if task == "bolt_and_nut_to_fixture" or ("nut" in text and "bolt" in text):
            self._remaining = ["nut", "bolt_hole"]
        elif "tray" in text or task == "bolt_to_tray":
            self._remaining = ["tray"]
        elif "nut" in text:
            self._remaining = ["nut"]
        elif "bolt" in text and ("hole" in text or "bore" in text):
            self._remaining = ["bolt_hole"]
        self._next_plan(obs)

    def _next_plan(self, obs: dict) -> None:
        self._plan = None
        if not self._remaining:
            return
        skill = self._remaining.pop(0)
        images = {k: _img(v) for k, v in obs["images"].items()}
        jp = np.asarray(obs["proprio"]["joint_pos"], float)
        scene = detect_scene(images, calibrate=False, joint_pos=jp)
        self._scene = scene
        if skill == "nut":
            candidates = [d for d in scene.parts if d.elongation <= 1.8 and d.size_m >= 0.025]
        elif skill == "bolt_hole":
            candidates = [d for d in scene.parts if d.elongation > 1.8 and 0.025 <= d.size_m <= 0.12]
            candidates.sort(key=lambda d: -d.score)
            if obs.get("task_id") == "bolt_and_nut_to_fixture" or (
                    "nut" in obs.get("instruction", "").lower() and
                    "bolt" in obs.get("instruction", "").lower()):
                distinct = []
                for d in candidates:
                    if all(np.linalg.norm(d.xyz_base[:2] - other.xyz_base[:2]) > 0.06
                           for other in distinct):
                        distinct.append(d)
                if len(distinct) < 2 or min(d.size_m for d in distinct[:2]) > 0.8 * max(
                        d.size_m for d in distinct[:2]):
                    print("[rc] skip bolt_hole: cannot distinguish the smaller bolt", flush=True)
                    return
                candidates = [min(distinct[:2], key=lambda d: d.size_m)]
        else:
            if "washer" in obs.get("instruction", "").lower():
                candidates = [d for d in scene.parts if d.elongation <= 1.8 and d.size_m > 0.04]
            else:
                candidates = scene.parts
        det = self._corrector.rank(skill, candidates)
        if det is None:
            print(f"[rc] skip {skill}: no target", flush=True)
            return
        if skill == "bolt_hole" and det.xyz_base[2] < TABLE_Z + 0.035:
            print("[rc] skip bolt_hole: bolt appears flat or orientation is uncertain", flush=True)
            return
        seat = seat_targets(scene)[{"tray": "tray", "nut": "hex_m30", "bolt_hole": "bore_m16"}[skill]]
        xy, yaw, tip_z = self._corrector.grasp(skill, det)
        has_prior = skill in self._corrector.skills
        release_xyz, release_tilt = self._corrector.place(skill, seat)
        thin = skill == "tray" and "washer" in obs.get("instruction", "").lower()
        self._plan = PickPlan(xy, yaw, tip_z, seat, thin=thin,
                              tray_yaw=scene.fixture_yaw + (math.pi / 2 if skill == "nut" else 0),
                              release_xyz=release_xyz if has_prior else None,
                              grasp_tilt=self._corrector.prior(skill, "grasp_tilt_deg") or 0,
                              release_tilt=release_tilt,
                              approach_height=self._corrector.prior(skill, "approach_height") or 0.1,
                              close_grip=0 if thin else (self._corrector.prior(skill, "grasp_opening") or 0),
                              grasp_heading=self._corrector.prior(skill, "grasp_tilt_heading_deg") or 0,
                              release_heading=self._corrector.prior(skill, "release_tilt_heading_deg") or 0,
                              fixture=(scene.fixture_xy, scene.fixture_yaw, FIXTURE_HALF)
                              if skill != "tray" else None, skill=skill)
        self._grasp_clamps += int(self._plan.tip_z_clamped)

    # --------------------------------------------------------------- action emission

    def _fill_queue(self, proprio: dict) -> None:
        if self._plan is None or self._plan.done:
            return
        prev_phase = self._plan.phase
        self._active_phase = prev_phase
        self._active_skill = self._plan.skill
        seg = self._plan.next_segment(self._q_tgt, self._grip, proprio.get("gripper"),
                                      proprio.get("joint_pos"))
        if prev_phase == "close" and self._plan.close_tip_z_clamped:
            self._close_clamps += 1
        if seg is None:
            self._fail = f"ik_or_clearance_{prev_phase}"
            print(f"[rc] skip {self._plan.skill}: {self._fail} {self._plan.failure_detail}", flush=True)
            self._plan.done = True
            return
        acts, self._q_tgt, self._grip = seg
        self._queue += acts
        if prev_phase == "close" and self._plan.thin:
            # The gripper motor lags ~1 s: hold until the pads really reach the
            # rim (grip < ~0.5) before the plan's lift segment runs.
            self._grip_wait = 100

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        ep, step = obs.get("episode_id"), int(obs.get("step", 0))
        if ep != self._ep or step == 0:
            self._reset(ep)
            self._step = step
            self._q_tgt = np.asarray(obs["proprio"]["joint_pos"], float).copy()
            self._plan_from_scene(obs)
        while not self._fail and self._remaining and (
                self._plan is None or (self._plan.done and not self._queue)):
            self._next_plan(obs)
        if self._fail or self._plan is None:
            hold = {"type": "joint_delta", "values": [0.0] * 6, "gripper": self._grip}
            return {"type": "action_chunk", "actions": [hold]}
        if self._grip_wait > 0:
            # Dwell closed until the reported grip reaches the part (thin pinch).
            self._grip_wait -= 1
            if float(obs["proprio"]["gripper"]) > 0.5:
                hold = {"type": "joint_delta", "values": [0.0] * 6, "gripper": 0.0}
                return {"type": "action_chunk", "actions": [hold]}
            self._grip_wait = 0
        if (not self._queue and not self._plan.done and self._plan.fixture is not None
                and not (self._plan.skill == "nut" and self._plan.phase == "lift")):
            desired = kin.fk_gripper(self._q_tgt)
            actual = kin.fk_gripper(np.asarray(obs["proprio"]["joint_pos"], float))
            desired_tip = desired[:3, 3] + TIP_OFFSET * desired[:3, 2]
            actual_tip = actual[:3, 3] + TIP_OFFSET * actual[:3, 2]
            error = float(np.linalg.norm(desired_tip - actual_tip))
            if error > 0.005:
                self._active_phase = f"settle_{self._plan.phase}"
                self._active_skill = self._plan.skill
                self._settle_count += 1
                if self._settle_count > 40:
                    self._fail = "tracking_timeout"
                    self._plan.failure_detail = {"phase": self._active_phase, "tip_error_m": error}
                    print(f"[rc] skip {self._plan.skill}: tracking error {error:.4f}m", flush=True)
                hold = {"type": "joint_delta", "values": [0.0] * 6, "gripper": self._grip}
                return {"type": "action_chunk", "actions": [hold]}
            self._settle_count = 0
        while not self._queue and not self._plan.done:
            self._fill_queue(obs["proprio"])
        if not self._queue:
            self._queue = [{"values": [0.0] * 6, "gripper": self._grip}]
        acts = []
        for a in self._queue[:16]:
            acts.append({"type": "joint_delta",
                         "values": [float(np.clip(v, -kin.STEP_LIMIT, kin.STEP_LIMIT))
                                    for v in a["values"]],
                         "gripper": self._grip if a["gripper"] is None else a["gripper"]})
        self._queue = self._queue[16:]
        return {"type": "action_chunk", "actions": acts,
                "chunk_len": len(acts)}
