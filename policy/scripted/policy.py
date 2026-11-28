"""Camera-based scripted policy (v1: the tray task).

Each episode:  home --(fit fixture from the wrist camera)--> survey pose --(detect parts top-down)--> pick the target
from the instruction --> approach, descend, close --> check the grasp from the gripper reading (re-survey and retry
if it missed) --> lift, carry over the tray, lower, open, retreat.

Motion is planned as absolute joint targets (one per 20 Hz step) and sent as joint deltas from our own copy of the
commanded target, through the safety layer (flange speed cap, safety box, J1/J3 ranges).
"""
from __future__ import annotations

import base64
import io
import math
import os
import time
from collections import deque
from typing import Any

import numpy as np
from PIL import Image

from rc_sdk.policy import Policy

from . import fallback, geom, ik, motion, perception, planner, skill_hole, skill_pocket, skill_washer
from . import vlm_planner  # VLM goal planner hook: a no-op without /weights + GPU
from . import goal_copy, perception_wide  # goal-copy / whole-table hook (emilija/goal-copy)

try:
    from ..safety import inside, limit_step
except ImportError:  # pragma: no cover
    from policy.safety import inside, limit_step

GRASP_Z = -0.0473      # gripperframe height (base frame) for lying bolts: measured from 258 successful sim demos
GRASP_Z_WASHER = -0.054  # a 5 mm washer needs the pads lower (engine test: holds from -0.052 down)
GRASP_Z_HIGH = -0.010  # retry height when the fingers were blocked (standing bolt: grasp near its top)
SURVEY_RESYNC_HOLDS = 10   # holds of 4 steps (~2 s) at the survey pose before re-syncing the command
CARRY_Z = 0.15         # transfers well above the fixture top (-0.072)
RELEASE_Z = 0.02       # over the tray
RELEASE_Z_SMALL_WASHER = 0.145
CLOSE_STEPS, OPEN_STEPS = 10, 6
HELD = (0.12, 0.92)    # proprio gripper after closing: ~0.07 = closed on nothing, 1.0 = never closed
SETTLE_STEPS = 3       # let the arm (which lags its command ~1 step) reach the bottom before closing
MAX_ATTEMPTS = 3
CHUNK = 16
# "stand the bolt upright in the tray": one mechanism - "hole_v2" (skill_hole.run_tray_standing, emilija/hole-v2)
# or "main" (skill_hole.run + plan_stand_in_tray, origin/main 1b99226); RC_STAND_TRAY overrides for A/B runs
STAND_TRAY = os.environ.get("RC_STAND_TRAY", "hole_v2")
MAX_GOALS = 4          # never more placements than this (a task has 1-2; "every washer" a few)
LOOK_Z = 0.22          # gripperframe height for close-up size checks ("the smaller bolt")
WIDE_LOOKS = 3         # goal-copy hook: wide looks (perception_wide.extra_views) per episode
GOAL_COPY = True       # goal-copy hook: goal_copy.goal_targets when the planner finds nothing
VERIFY_LOOKS = 0       # goal-copy hook: verify looks from home after the plan runs out. Off: fallback.py's review
                       # owns "done" (seat check + retry rounds); set 1-2 to run ours after its final round
VERIFY_BEFORE_STEP = 880   # only while this many of the 1200 steps are not yet used
UNROTATED_MOUNT_OFFSET = 7 * math.pi / 8


def _rgb(b64: str) -> np.ndarray:
    with Image.open(io.BytesIO(base64.b64decode(b64))) as im:
        return np.asarray(im.convert("RGB"))


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _tool_yaw(q) -> float:
    R = geom.gripperframe(q)[:3, :3]
    return math.atan2(R[1, 1], R[0, 1])     # heading of the finger-open axis (y)


def _mount_offset(q, ee_quat) -> float:
    """Recognise the published tool mount using the measured palm orientation (wxyz)."""
    if ee_quat is None:
        return 0.0
    w, x, y, z = ee_quat
    finger_axis = np.array([2 * (x * y - w * z), 1 - 2 * (x * x + z * z), 2 * (y * z + w * x)])
    local = geom.gripperframe(q)[:3, :3].T @ finger_axis
    if abs(local[2]) < 0.05 and abs(_wrap(math.atan2(-local[0], local[1]) + UNROTATED_MOUNT_OFFSET)) < 0.05:
        return UNROTATED_MOUNT_OFFSET
    return 0.0


def _near(yaw: float, ref: float) -> float:
    """The gripper is symmetric: yaw and yaw + pi grasp the same way. Pick the one nearer ref (less wrist turning)."""
    return min((yaw, yaw + math.pi), key=lambda v: abs(_wrap(v - ref)))


def _kinds(text: str) -> list[str]:
    """Part kinds named in the instruction, in the order they appear."""
    found = []
    for word, kind in (("washer", "washer"), ("nut", "nut"), ("bolt", "bolt"), ("screw", "bolt")):
        i = text.find(word)
        if i >= 0:
            found.append((i, kind))
    return [k for _, k in sorted(found)] or ["bolt"]


def _is_ring(d):
    return d["hole"] > 0.27 and 0.045 < d["length"] < 0.08


def _is_nut(d):
    return 0.03 < d["hole"] <= 0.27 and 0.03 < d["length"] < 0.075


def _is_bolt(d):
    return d["hole"] <= 0.05 and (d["length"] > 0.05 or d["length"] > 1.5 * d["width"])



SIZE_WORDS = ("smaller", "shorter", "smallest", "shortest", "small ", "larger", "longer", "largest", "longest",
              "bigger", "biggest", "large ", "big ", "long ")


def _pool(dets: list[dict], kind: str) -> list[dict]:
    pool = {"washer": [d for d in dets if _is_ring(d)], "nut": [d for d in dets if _is_nut(d)],
            "bolt": [d for d in dets if _is_bolt(d)]}[kind]
    if not pool:   # fall back on size alone
        pool = [d for d in dets if (0.045 < d["length"] < 0.08)] if kind != "bolt" else dets
    return pool


def _joined_length(main: dict, near: list[dict]) -> float:
    """Length of a part seen in pieces (a bolt split by glare or a dark head): the extent, along the main piece's axis,
    of every piece lying on that axis line."""
    ax = np.array([math.cos(main["axis_yaw"]), math.sin(main["axis_yaw"])])
    c = np.asarray(main["xy"], float)
    ends = []
    for z in near:
        r = np.asarray(z["xy"], float) - c
        if abs(r @ np.array([-ax[1], ax[0]])) > 0.015 or np.linalg.norm(r) > 0.08:
            continue
        za = np.array([math.cos(z["axis_yaw"]), math.sin(z["axis_yaw"])])
        for sgn in (-1, 1):
            ends.append(float((r + sgn * za * z["length"] / 2) @ ax))
    return max(ends) - min(ends) if ends else main["length"]


def choose_target(dets: list[dict], instruction: str, kind: str | None = None, tray_xy=None) -> dict | None:
    """The part the instruction asks for, among the detections."""
    if not dets:
        return None
    text = (instruction or "").lower()
    kind = kind or _kinds(text)[0]
    pool = _pool(dets, kind)
    if not pool:
        return None
    if tray_xy is not None and ("nearer" in text or "closer" in text or "nearest" in text):
        return min(pool, key=lambda d: math.hypot(d["xy"][0] - tray_xy[0], d["xy"][1] - tray_xy[1]))
    if tray_xy is not None and ("farther" in text or "further" in text):
        return max(pool, key=lambda d: math.hypot(d["xy"][0] - tray_xy[0], d["xy"][1] - tray_xy[1]))
    if any(w in text for w in ("smaller", "shorter", "smallest", "shortest", "small ")):
        return min(pool, key=lambda d: d["length"])
    return max(pool, key=lambda d: d["length"])


class ScriptedTray(Policy):
    def __init__(self) -> None:
        self._reset(None)

    def _reset(self, episode) -> None:
        self.episode = episode
        self.queue: deque = deque()
        self.cmd: np.ndarray | None = None
        self.mount_offset = 0.0
        self.gripper = 1.0
        self.sent_gripper = 1.0
        self.phase = "start"
        self.fixture = None
        self.target = None
        self.attempts = 0
        self.blocked = False
        self.leaning_pick = False
        self.todo = None
        self.looks = []
        self.look_q = None
        self.stack_views = set()
        self.refused = False
        self.cands = []
        self.measured = None
        self.memo = None
        self.skill = None
        self.fb = self.fb_goal = None  # fallback.py state; the planner goal a skill is working on
        self.log: list[str] = []
        self.evidence = None       # planner.GoalEvidence from the step-0 vs goal images
        self.n_goals = None        # placed + remaining goals at the latest survey
        self.stand_ly = None       # a later goal stands a bolt in the tray: its preferred spot (skill_hole)
        self.tray_placed = []      # where this episode's tray parts were let go
        self.placed = 0            # bumped by the tray path and by the seat skills
        self.goal = None           # the goal being worked on
        self.done_goals: list = [] # {kind, seat} of the placed goals: the planner skips the wants they satisfied
        self.track: list = []      # xy of parts planned so far (nudged parts keep counting as goal parts)
        self.missed: list = []     # xy of missed grasps: an unordered multi-part plan tries the other part first
        self.vlm_ctx = None        # VLM hook: (step-0 views, goal views, step-0 joints)
        self.vlm_plan = None       # VLM hook: goals chosen at the first survey (False: the rule plan was kept)
        # >>> goal-copy / whole-table hook
        self.wide_left = WIDE_LOOKS  # extra wrist views past the survey's blind spots, per episode
        self.wide_views = None       # [(dets, q)] being collected; the survey's first
        self.wide_todo: list = []
        self.wide_q = None
        self.wide_fresh = False      # the detections in hand are a merged wide look
        self.gc_total = None         # goal-copy: goals it found the first time it was used
        self.images0 = self.goal_images = None   # step-0 / goal views (verify looks compare against them)
        self.evidence0 = None        # the step-0 evidence (a verify look replaces self.evidence)
        self.verifies = 0
        self.verify_q = None
        # <<< goal-copy / whole-table hook

    def load(self) -> None:
        geom.G()                       # read geometry.json once
        perception._robot_mask()
        try:                           # VLM goal planner hook (vlm_planner.py): loads Qwen only if /weights + GPU
            vlm_planner.load(self._say)
        except Exception as exc:  # pragma: no cover
            self._say(f"vlm planner load error: {exc!r}")

    # ---------------------------------------------------------------- helpers
    def _say(self, msg: str) -> None:
        print(f"[scripted] {msg}", flush=True)

    def _push(self, qs, gripper=None) -> None:
        g = self.gripper if gripper is None else gripper
        for q in qs:
            self.queue.append((np.asarray(q, float), g))
        if gripper is not None:
            self.gripper = gripper

    def _hold(self, n: int, gripper=None) -> None:
        q = self.queue[-1][0] if self.queue else self.cmd
        self._push([q] * n, gripper)

    def _last_q(self):
        return self.queue[-1][0] if self.queue else self.cmd

    def _measured_joints(self, obs):
        q = np.array(obs["proprio"]["joint_pos"], dtype=float)
        # A constant wrist offset changes absolute targets only. Relative actions are unchanged.
        q[5] -= self.mount_offset
        return q

    def _emit(self) -> dict:
        actions = []
        while self.queue and len(actions) < CHUNK:
            q, g = self.queue.popleft()
            delta = np.clip(q - self.cmd, -0.05, 0.05)
            delta, ok = limit_step(self.cmd, delta)
            wrist_limit = self.mount_offset and abs(self.cmd[5] + delta[5] + self.mount_offset) > 2 * math.pi
            if not ok or wrist_limit:
                self._say("safety layer refused a step; holding")
                self.queue.clear()
                self.refused = True
                if self.mount_offset:
                    self.gripper = self.sent_gripper
                break
            self.cmd = self.cmd + delta
            self.sent_gripper = g
            actions.append({"type": "joint_delta", "values": [float(v) for v in delta], "gripper": float(g)})
        if not actions:
            actions = [{"type": "joint_delta", "values": [0.0] * 6, "gripper": float(self.gripper)}]
        return {"type": "action_chunk", "actions": actions}

    # ---------------------------------------------------------------- phases
    # ---------------------------------------------------------------- VLM goal planner hook (vlm_planner.py)
    def _check_vlm_goals(self, text, proposed, rule_goals):
        """Use the rule planner's verified assignment for size-qualified VLM picks."""
        wants = planner.parse_instruction(text)
        washer_stack = any(want.on == "washer" for want in wants)
        size_kinds = {want.kind for want in wants
                      if want.size is not None or want.select in planner.SIZE_SELECTORS}
        excluded = planner.negated_kinds(text)
        used_seats = {goal["seat"]: goal["kind"] for goal in self.done_goals if goal["seat"] not in ("tray", None)}
        checked = []
        for proposed_goal in proposed:
            part, kind, seat = proposed_goal["part"], proposed_goal["kind"], proposed_goal["seat"]
            through_washer = proposed_goal.get("on") == "washer" and used_seats.get(seat) == "washer"
            if kind in excluded or (seat in used_seats and not through_washer) or fallback._stays(self, part):
                return None
            if washer_stack or "any" in size_kinds or kind in size_kinds:
                verified = next((goal for goal in rule_goals if goal["kind"] == kind and goal["seat"] == seat
                                 and math.dist(goal["part"]["xy"], part["xy"]) < 0.02), None)
                if verified is None:
                    return None
                proposed_goal = verified
            checked.append(proposed_goal)
        return checked

    def _vlm_goals(self, obs, text, dets, goals):
        """At the first survey ask Qwen for the plan and keep it if vlm_planner.choose() prefers it (rule plan empty
        or contradicting the goal picture); later surveys re-attach the remaining VLM goals to fresh detections.
        Returns the rule goals unchanged when Qwen is not loaded or fails."""
        if not vlm_planner.ready():
            return goals
        try:
            if self.vlm_plan is None and self.n_goals is None and self.vlm_ctx is not None:
                cams, goal, j0 = self.vlm_ctx
                clean = planner._clean(dets, self.fixture)
                vg = vlm_planner.plan(obs.get("instruction") or text, clean, self.fixture, cams, goal, j0,
                                      survey=_rgb(obs["images"]["wrist"]), log=self._say,
                                      evidence=self.evidence)
                if vg:
                    vg = self._check_vlm_goals(text, vg, goals)
                    if vg is None:
                        self._say("vlm hook: proposed assignment failed goal checks")
                chosen, src = vlm_planner.choose(goals, vg, self.evidence, vlm_planner.MODE, text=text)
                self.vlm_plan = list(chosen) if src == "vlm" else False
                self._say(f"vlm hook: using the {src} plan: {planner.describe(chosen)}")
            if self.vlm_plan:
                remaining = vlm_planner.rematch(self.vlm_plan[self.placed:], planner._clean(dets, self.fixture))
                checked = self._check_vlm_goals(text, remaining, goals)
                if checked is not None:
                    return checked
                self.vlm_plan = False
        except Exception as exc:  # never break the episode
            self._say(f"vlm hook error: {exc!r}"); self.vlm_plan = False
        return goals

    def _plan_pick(self, joints, rgb=None) -> bool:
        t = self.target
        yaw0 = _tool_yaw(self._last_q())
        x, y = t["xy"]
        axis_yaw = t["axis_yaw"]
        tray_goal = self.goal if self.goal and self.goal["seat"] == "tray" and self.goal["part"] is t else {}
        tray_kind = tray_goal.get("kind")
        self.leaning_pick = (t.get("cut", False) and t["hole"] <= 0.05
                             and (t["length"] >= 0.104 or (tray_kind == "bolt" and t["length"] > 0.03))
                             and skill_hole.fixture_gap(self.fixture, t["xy"]) < 0.075)
        upright_pick = (tray_kind == "bolt" and not self.leaning_pick and (
            tray_goal.get("shadow_recovered") or (0.042 < t["length"] < 0.080 and t["hole"] <= 0.05
                and any(math.dist(t["xy"], xy) < 0.04 for xy in self.missed))))
        if self.leaning_pick:
            if rgb is not None and t["length"] < 0.075:
                nearby = [d for d in perception.detect_parts(rgb, joints, near_fixture=True)
                          if math.dist(d["xy"], t["xy"]) < 0.025 and d["length"] > t["length"]
                          and not planner._on_fixture(d["xy"], self.fixture)]
                t = max(nearby, key=lambda d: d["length"], default=t)
            # For a bolt leaning against the fixture, project the head and shank at different heights.
            camera, focal = geom.wrist_camera(joints), geom.focal("wrist")
            ends = np.asarray([t["head_end"], t["tail_end"]])
            uv, _ = geom.project(camera, focal, np.c_[ends, np.full(2, perception.TABLE_Z + 0.01)])
            head = geom.to_plane(camera, focal, uv[:1], perception.TABLE_Z + 0.020)[0]
            tail = geom.to_plane(camera, focal, uv[1:], perception.TABLE_Z + 0.110)[0]
            axis_yaw = math.atan2(tail[1] - head[1], tail[0] - head[0])
            x, y = geom.to_plane(camera, focal, [t["uv"]], perception.TABLE_Z + 0.045)[0, :2]
        elif upright_pick:
            x, y = geom.to_plane(geom.wrist_camera(joints), geom.focal("wrist"),
                                 [t["uv"]], perception.TABLE_Z + 0.034)[0, :2]
        if "hole" in t and t["hole"] > 0.15:      # washer: any heading
            yaw = _near(yaw0, yaw0)
        else:                                      # bolt: fingers across its long axis
            yaw = _near(axis_yaw + math.pi / 2, yaw0)
        R = ik.rot_topdown(yaw)
        z = GRASP_Z_WASHER if t["hole"] > 0.27 or (t["hole"] > 0.03 and t["length"] < 0.08) else GRASP_Z
        if tray_kind == "washer" and t.get("cut") and t["hole"] <= 0.03:
            z = GRASP_Z_WASHER
        if self.blocked or self.leaning_pick:      # keep clear of a standing or leaning bolt
            z = GRASP_Z_HIGH
        elif upright_pick:
            z = GRASP_Z_HIGH - 0.012
        q = self._last_q()
        a = motion.move_to(q, [x, y, CARRY_Z], R)
        if a is None:
            return False
        b = motion.cart_path(a[-1], [x, y, z], R)
        if b is None:
            return False
        self._push(a, 1.0); self._push(b, 1.0); self._hold(SETTLE_STEPS, 1.0); self._hold(CLOSE_STEPS, 0.0)
        c = motion.cart_path(self._last_q(), [x, y, z + 0.06], R)
        if c is None:
            return False
        self._push(c, 0.0); self._hold(3, 0.0)
        self.grasp_R = R
        return True

    def _look_q(self, xy, q0):
        """Joints that put the wrist camera straight above xy at LOOK_Z (camera axis on the part)."""
        R, tgt = ik.rot_topdown(_tool_yaw(q0)), np.asarray(xy, float)
        g, q = tgt.copy(), np.asarray(q0, float)
        for _ in range(3):
            q = ik.solve([g[0], g[1], LOOK_Z], R, q)
            if q is None:
                return None
            hit = geom.to_plane(geom.wrist_camera(q), geom.focal("wrist"), np.array([[320.0, 180.0]]), perception.TABLE_Z)[0, :2]
            g = g + (tgt - hit)
        return q

    def _next_look(self) -> bool:
        """Queue the move to the next candidate's close-up. False when none is left."""
        while self.looks:
            d = self.looks[0]
            q = self._look_q(d["xy"], self._last_q())
            path = motion.joint_path(self._last_q(), q) if q is not None else []
            if q is not None and all(inside(p) for p in path):    # a look the safety layer would refuse: skip it
                self._push(path, 1.0); self._hold(SETTLE_STEPS, 1.0)
                self.look_q = q
                return True
            self.looks.pop(0)
        return False

    def _retreat_path(self):
        """Back to the survey pose from the commanded pose, staying inside the safety limits (straight up first if
        the direct joint move would leave them). None if neither does."""
        q = np.asarray(self.cmd, float)
        direct = motion.joint_path(q, perception.SURVEY_Q)
        if all(inside(p) for p in direct):
            return direct
        T = geom.gripperframe(q)
        up = motion.cart_path(q, list(T[:2, 3]) + [max(T[2, 3] + 0.08, 0.15)], T[:3, :3]) or []
        path = up + motion.joint_path(up[-1] if up else q, perception.SURVEY_Q)
        return path if all(inside(p) for p in path) else None

    def _recover(self) -> bool:
        """A step was refused (it would have left the safety limits) in a skill or a close-up look: instead of
        holding there for the rest of the episode, go back to the survey pose and re-plan. False: not handled."""
        if self.phase not in ("skill", "measure", "survey", "stack_look"):
            return False
        path = self._retreat_path()
        if path is None:
            return False
        self._say("re-planning from the survey pose after the refused step")
        self._push(path, 1.0); self._hold(6, 1.0)
        if self.phase == "measure":                 # drop that look, keep the survey's size for it
            if self.looks:
                self.looks.pop(0)
            if self._next_look():
                return True
            self.measured = self.cands
        elif self.phase == "skill" and hasattr(self.skill, "on_refused"):
            self.skill.on_refused(); return True
        self.skill = None
        self.attempts += 1
        self.phase = "survey" if self.attempts < MAX_ATTEMPTS else "done"
        return True

    def _tray_xy(self):
        if self.fixture is None:
            return None
        fx, fy, fyaw = self.fixture
        lx, ly = geom.G()["seats_in_fixture_frame"]["tray"]["local_xy"]
        c, s = math.cos(fyaw), math.sin(fyaw)
        return fx + c * lx - s * ly, fy + s * lx + c * ly

    def _plan_place(self) -> bool:
        fx, fy, fyaw = self.fixture
        tx, ty = self._tray_xy()
        if self.stand_ly is not None:           # a bolt will stand in the tray later: keep the rest of it free
            dy = 0.085
            tx, ty = tx - math.sin(fyaw) * dy, ty + math.cos(fyaw) * dy
        elif (self.n_goals or 1) > 1:           # several parts for the tray: one half each, so they don't stack
            dy = -0.04 if self.placed % 2 == 0 else 0.04
            tx, ty = tx - math.sin(fyaw) * dy, ty + math.cos(fyaw) * dy
        self.tray_placed.append((float(tx), float(ty)))
        yaw0 = _tool_yaw(self._last_q())
        small_washer = (self.goal and self.goal["seat"] == "tray" and self.goal["kind"] == "washer"
                        and planner.footprint(self.target) <= 0.052)
        yaw = yaw0 if small_washer else _near(fyaw, yaw0)
        R = ik.rot_topdown(yaw)
        q = self._last_q()
        up = motion.cart_path(q, list(geom.gripperframe(q)[:2, 3]) + [CARRY_Z], self.grasp_R)
        if up is None:
            return False
        self._push(up, 0.0)
        a = motion.move_to(self._last_q(), [tx, ty, CARRY_Z], R)
        if a is None:
            return False
        self._push(a, 0.0)
        release_z = RELEASE_Z_SMALL_WASHER if small_washer else RELEASE_Z
        b = motion.cart_path(self._last_q(), [tx, ty, release_z], R)
        if b is None:
            return False
        self._push(b, 0.0); self._hold(OPEN_STEPS, 1.0)
        r = motion.cart_path(self._last_q(), [tx, ty, CARRY_Z], R)
        if r is not None:
            self._push(r, 1.0)
        return True

    @staticmethod
    def _fmt(t) -> dict | None:
        return None if t is None else {k: (round(v, 3) if isinstance(v, float) else v) for k, v in t.items() if k in ('xy', 'length', 'width', 'hole')}

    # seat name -> skill(policy, goal, obs, joints); teammates register hole / pocket skills here
    SEAT_SKILLS: dict = skill_washer.register({**skill_pocket.SEAT_SKILLS, **{b: skill_hole.run for b in ("bore_m16", "bore_m24", "bore_m30")}})

    def _plan_seat(self, goal, obs, joints, goals=()) -> None:
        """Dispatch a planner goal to its seat skill, with the fallback's retry state."""
        if (goal := fallback.next_goal(self, goal, goals)) is None:
            return
        skill = skill_hole.run if self._stand_tray(goal) else self.SEAT_SKILLS.get(goal["seat"])
        self.goal = self.fb_goal = goal
        if skill is not None:
            if skill(self, goal, obs, joints) is not False:
                return
            self._say(f"{goal['seat']} skill declined")
        self._say(f"no skill for {goal['seat']}"); fallback.engage(self, obs, joints, goal)

    @staticmethod
    def _stand_tray(goal):
        return (STAND_TRAY == "main" and goal["seat"] == "tray" and goal["kind"] == "bolt" and goal.get("pose") == "standing"
                and goal["part"]["length"] > 0.075)

    def _try_stack_view(self, dets):
        """Look into the survey's blind spot once per stack placement."""
        if self.placed in self.stack_views:
            return False
        self.stack_views.add(self.placed)
        path = motion.move_to(self._last_q(), [0.62, -0.16, 0.37], ik.rot_topdown(math.pi / 2))
        if not path or not all(inside(q) for q in path):
            return False
        self.cands, self.look_q = dets, path[-1]
        self._say("stack: searching from a second survey view")
        self._push(path, 1.0); self._hold(6, 1.0)
        self.phase = "stack_look"
        return True

    def _find_unplanned_small_bolt(self, text, obs, joints, dets):
        """A tall M16 bolt can show only a short sliver next to the fixture."""
        ev = self.evidence
        if ev is None or self.fixture is None or ev.filled(planner.BORES) != ["bore_m16"]:
            return None
        wants = planner.parse_instruction(text)
        if len(wants) != 2 or not any(g["kind"] == "nut" for g in self.done_goals):
            return None
        remaining = planner._remaining(wants, self.done_goals)
        if len(remaining) != 1 or (remaining[0].kind, remaining[0].select, remaining[0].seat) != (
                "bolt", "small", "match:hole"):
            return None
        stationary = [d["xy"] for d in dets if max(d["length"], d["width"]) > 0.025
                      and ev.part_change(d) < planner.STAYS]

        def candidates(parts):
            return [d for d in parts
                    if 0.018 <= d["length"] <= 0.041 and 0.009 <= d["width"] <= 0.029 and d["hole"] < 0.05
                    and not planner._on_fixture(d["xy"], self.fixture) and ev.part_change(d) > planner.MOVED
                    and all(math.dist(d["xy"], xy) > 0.065 for xy in stationary)]

        possible = candidates(dets)
        if not possible:
            local = perception.detect_parts(_rgb(obs["images"]["wrist"]), joints, local=True, near_fixture=True)
            possible = candidates(local)
        if len(possible) != 1:
            return None
        return {"kind": "bolt", "part": possible[0], "size": 16, "seat": "bore_m16", "seat_from": "evidence",
                "reacquire": True, "stationary": stationary}

    def _find_unplanned_evidence_part(self, text, obs, joints, dets):
        """Recover a single clipped / on-edge / shadowed bolt or nut when goal evidence confirms one seat."""
        ev = self.evidence
        if ev is None or self.fixture is None:
            return None
        remaining = planner._remaining(planner.parse_instruction(text), self.done_goals)
        if len(remaining) != 1:
            return None
        w = remaining[0]
        if w.kind not in ("bolt", "nut") or w.seat == "tray" or w.select in planner.SIZE_SELECTORS:
            return None
        done_seats = {g["seat"] for g in self.done_goals}
        group = planner.BORES if w.kind == "bolt" else planner.POCKETS
        filled = [s for s in ev.filled(group) if s not in done_seats]
        if len(filled) != 1:
            return None
        seat = filled[0]
        if w.size is not None and seat != planner.seat_for(w.kind, w.size):
            return None

        def candidates(parts):
            return [d for d in parts
                    if max(d["length"], d["width"]) >= 0.014
                    and not planner._on_fixture(d["xy"], self.fixture)
                    and ev.part_change(d) > planner.MOVED]

        possible = candidates(dets)
        if not possible:
            local = perception.detect_parts(_rgb(obs["images"]["wrist"]), joints,
                                            local=True, near_fixture=True, local_contrast=20)
            possible = candidates(local)
        if len(possible) != 1:
            return None
        size = int(seat.split("_m")[1])
        return {"kind": w.kind, "part": possible[0], "size": size, "seat": seat,
                "seat_from": "evidence", "reacquire": True}

    def _pick_target(self, text, dets, joints) -> None:
        self._say(f"survey: {len(dets)} parts; target {None if self.target is None else {k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.target.items() if k in ('xy', 'length', 'width', 'hole')}}")
        if self.target is None or not self._plan_pick(joints):
            self._say("no target / no plan; holding"); self.phase = "done"; return
        self.attempts += 1
        self.phase = "check"

    # >>> goal-copy / whole-table hook ------------------------------------------------------------------
    def _wide_look(self, dets, joints, goals) -> bool:
        """Start a wide look (extra wrist views) when the goal picture shows more than the survey explains. True if
        started (motion queued, phase "wide")."""
        fresh, self.wide_fresh = self.wide_fresh, False
        if fresh or self.wide_left <= 0 or self.fixture is None or self.placed >= MAX_GOALS:
            return False
        done = {g["seat"] for g in self.done_goals if g.get("seat")}
        if self.evidence is not None:
            need = perception_wide.unexplained(self.evidence, dets, self.fixture, done) or (not goals and not self.placed)
        else:
            need = not goals and not self.placed
        if not need:
            return False
        self.wide_left -= 1
        self.wide_views = [(list(dets), np.asarray(joints, float))]
        self.wide_todo = list(perception_wide.extra_views())
        self._say(f"wide look: the goal picture is not explained by {len(dets)} survey parts; {len(self.wide_todo)} extra views")
        if not self._wide_next():
            self.wide_views = None
            return False
        self.phase = "wide"
        return True

    def _wide_next(self) -> bool:
        while self.wide_todo:
            q = np.asarray(self.wide_todo.pop(0), float)
            path = motion.joint_path(self._last_q(), q)
            if all(inside(p) for p in path):
                self._push(path, 1.0); self._hold(SETTLE_STEPS, 1.0)
                self.wide_q = q
                return True
        return False

    def _wide_step(self, obs, joints) -> None:
        if self.wide_q is not None and np.abs(joints - self.wide_q).max() > 0.01:
            self._hold(2); return
        dets = perception.detect_parts(_rgb(obs["images"]["wrist"]), joints)
        self.wide_views.append((dets, np.asarray(joints, float)))
        if self._wide_next():
            return
        merged = perception_wide.merge(self.wide_views)
        self._say(f"wide look: {[len(d) for d, _ in self.wide_views]} parts per view -> {len(merged)} merged")
        self.wide_views, self.wide_q = None, None
        self._push(motion.joint_path(self._last_q(), perception.SURVEY_Q), 1.0); self._hold(6, 1.0)
        self.measured, self.wide_fresh = merged, True
        self.phase = "survey"

    def _goal_copy(self, goals, dets):
        """The planner found nothing (instruction not understood, or no part it names moves): copy the goal picture -
        moving parts to the seats that fill, matched by kind and size. Never a part the goal picture keeps."""
        if goals or not GOAL_COPY or self.evidence is None or self.fixture is None or self.placed >= MAX_GOALS:
            return goals
        if self.gc_total is not None and self.placed >= self.gc_total:
            return goals
        try:
            tg = goal_copy.goal_targets(None, self.fixture, dets, evidence=self.evidence)
        except Exception as exc:  # goal copy is optional
            self._say(f"goal copy failed: {exc!r}"); return goals
        done = {g["seat"] for g in self.done_goals if g.get("seat") and g["seat"] != "tray"}
        gc = [g for g in goal_copy.as_goals(tg) if g["seat"] not in done]
        if self.verifies and self.evidence0 is not None:
            # after a verify look a knocked decoy also differs from the goal: only parts that moved in the step-0
            # evidence, or that sit near a part we planned / missed, may be moved
            def allowed(d):
                ch = self.evidence0.part_change(d)
                return (ch == ch and ch > planner.MOVED) or any(
                    math.dist(d["xy"], xy) < planner.TRACK_R for xy in [*self.track, *self.missed])
            gc = [g for g in gc if allowed(g["part"])]
        self._say(f"goal copy: {goal_copy.describe(tg)}")
        if gc and self.gc_total is None:
            self.gc_total = self.placed + len(gc)
        return gc
    def _verify_start(self, obs) -> bool:
        """The plan ran out: go home and compare the views with the goal picture (closed loop)."""
        if self.verifies >= VERIFY_LOOKS or self.goal_images is None or self.placed == 0 or self.fixture is None \
                or int(obs.get("step") or 0) > VERIFY_BEFORE_STEP or self.queue:
            return False
        home = np.asarray(geom.G()["home_q"], float)
        path = motion.joint_path(self.cmd, home)
        if not all(inside(p) for p in path):
            T = geom.gripperframe(self.cmd)
            up = motion.cart_path(self.cmd, list(T[:2, 3]) + [max(T[2, 3], CARRY_Z)], T[:3, :3]) or []
            path = up + motion.joint_path(up[-1] if up else self.cmd, home)
            if not all(inside(p) for p in path):
                return False
        self.verifies += 1
        self._say(f"verify look {self.verifies}: back home to compare with the goal picture")
        self._push(path, 1.0); self._hold(SETTLE_STEPS + 4, 1.0)
        self.verify_q, self.phase = home, "verify"
        return True

    def _verify_step(self, obs, joints) -> None:
        if np.abs(joints - self.verify_q).max() > 0.01:
            self._hold(2); return
        cams = {k: _rgb(v) for k, v in (obs.get("images") or {}).items()}
        score = goal_copy.goal_match_score(cams, self.goal_images, ref_images=self.images0)
        ev = planner.GoalEvidence.from_images(cams, self.goal_images, joints, self.fixture)
        left = goal_copy.goal_delta(cams, self.goal_images, joints, self.fixture)
        # placements the goal view says did not land (their seat still differs): count them as not done
        undone = [g for g in self.done_goals if g.get("seat") and g["seat"] != "tray"
                  and ev.seat_change.get(g["seat"], 0.0) > goal_copy.FILLED]
        self._say(f"verify: match {score:.2f}; still differs: {[t['seat_guess'] for t in left]}; not landed: "
                  f"{[g['seat'] for g in undone]}")
        if not left or score > 0.92:
            self.phase = "done"; return
        for g in undone:
            self.done_goals.remove(g)
        self.placed = len(self.done_goals)
        self.goal = None
        self.evidence, self.gc_total, self.wide_left = ev, None, max(self.wide_left, 1)
        self.attempts = 0
        self._push(motion.joint_path(self._last_q(), perception.SURVEY_Q), 1.0); self._hold(6, 1.0)
        self.phase = "survey"
    # <<< goal-copy / whole-table hook ------------------------------------------------------------------

    def _step(self, obs) -> None:
        joints = self._measured_joints(obs)
        grip = float(obs["proprio"]["gripper"])
        if self.refused:
            self.refused = False
            if self._recover():
                return
        if self.phase == "done":            # finished or gave up: fallback.py checks the seats and retries
            fallback.on_done(self, obs, joints)
        if self.phase == "align":
            q = self.cmd.copy()
            q[5] += self.mount_offset
            self._push(motion.joint_path(self.cmd, q), 1.0)
            self._hold(6, 1.0)
            self.phase = "start"
        elif self.phase == "start":
            t0 = time.time()
            (x, y, yaw), score = perception.fit_fixture(_rgb(obs["images"]["wrist"]), joints)
            self.fixture = (x, y, yaw)
            self._say(f"fixture at ({x:.3f}, {y:.3f}) yaw {math.degrees(yaw):.1f} deg (fit {score:.3f}, {time.time()-t0:.1f}s)")
            try:   # the goal views: same cameras, arm at home, only the goal parts moved
                # The published goal wrist image was captured with a different wrist pose.
                views = ("left", "right") if self.mount_offset else ("wrist", "left", "right")
                cams = {k: _rgb(v) for k, v in (obs.get("images") or {}).items() if k in views}
                goal = {k: _rgb(v) for k, v in (obs.get("goal") or {}).items() if k in views}
                if goal:
                    self.vlm_ctx = (cams, goal, joints.copy())      # VLM hook
                    self.evidence = planner.GoalEvidence.from_images(cams, goal, joints, self.fixture)
                    self.images0, self.goal_images, self.evidence0 = cams, goal, self.evidence   # goal-copy hook
                    self._say("goal seats changed: " + str({k: round(v, 2) for k, v in self.evidence.seat_change.items() if v > 0.1}))
            except Exception as exc:  # evidence is optional
                self._say(f"goal evidence failed: {exc!r}"); self.evidence = None
            self._push(motion.joint_path(self.cmd, perception.SURVEY_Q), 1.0); self._hold(6, 1.0)
            self.phase = "survey"
        elif self.phase == "survey":
            text = (obs.get("instruction") or "").lower()
            washer_stack = any(w.on == "washer" for w in planner.parse_instruction(text))
            if self.measured is not None:       # back from the close-ups: plan with the measured sizes
                dets, self.measured = self.measured, None
            else:
                after_release = self.placed > 0 and self.goal is not None and self.goal["seat"] != "tray"
                if not perception.view_settled(joints, perception.SURVEY_Q, after_release):
                    # view_settled tolerates a small wrist roll after a release, but the engine's joint target can
                    # drift further from our copy (self.cmd) when it clamps a step we sent (seen: wrist 3 stuck 0.18
                    # rad off, constant, after a bolt insertion) and this wait then never ends. After ~2 s re-sync the
                    # copy to the measured joints and send the move again; after two re-syncs survey from where the
                    # arm is (the camera pose comes from the measured joints, so detection stays valid).
                    if self.queue:
                        self._hold(4); return
                    self._survey_wait = getattr(self, "_survey_wait", 0) + 1
                    if self._survey_wait % SURVEY_RESYNC_HOLDS:
                        self._hold(4); return
                    err = np.asarray(joints) - np.asarray(perception.SURVEY_Q)
                    resyncs = self._survey_wait // SURVEY_RESYNC_HOLDS
                    self._say(f"survey: arm stuck {np.abs(err).max():.3f} rad from the survey pose "
                              f"(joint {int(np.abs(err).argmax()) + 1}); re-sync #{resyncs}")
                    self.cmd = np.asarray(joints, float).copy()
                    if resyncs <= 2:
                        self._push(motion.joint_path(self.cmd, perception.SURVEY_Q), 1.0); self._hold(6, 1.0)
                        return
                self._survey_wait = 0
                fallback.watch(self, obs)
                rgb = _rgb(obs["images"]["wrist"])
                dets = perception.detect_parts(rgb, joints)
                if washer_stack:
                    soft = perception.detect_parts(rgb, joints, local=True, local_contrast=20)
                    dets += [d for d in soft if all(math.dist(d["xy"], p["xy"]) > 0.028 for p in dets)]
                bolts = [d for d in dets if d["hole"] <= 0.05 and d["length"] > 0.025]
                if len(bolts) > 1 and any(w in text + " " for w in SIZE_WORDS):
                    # survey sizes are unreliable far from the camera: measure each bolt-like part close up first
                    self.cands, self.looks = dets, list(bolts)
                    self._say(f"survey: {len(dets)} parts, {len(bolts)} bolt candidates; measuring close up")
                    if self._next_look():
                        self.phase = "measure"; return
            while self.goal is not None and self.placed > len(self.done_goals):   # a skill / the tray path placed it
                self.done_goals.append({"kind": self.goal["kind"], "seat": self.goal["seat"]})
            try:   # a planner crash must not end the episode: no goals -> the VLM / fallback / retry loop takes over
                goals = planner.plan_goals(text, dets, self.fixture, evidence=self.evidence, done=self.done_goals,
                                           track=self.track, refine_bores=bool(self.mount_offset))
            except Exception as exc:
                self._say(f"planner error {exc!r}; no goals"); goals = []
            # >>> goal-copy / whole-table hook: look past the survey's blind spots when the goal picture is not explained
            if self._wide_look(dets, joints, goals):
                return
            # <<< goal-copy / whole-table hook
            goals = self._vlm_goals(obs, text, dets, goals)            # VLM hook (no-op when Qwen is not loaded)
            if not goals and planner.shorter_tray_bolt_want(text, self.evidence):
                local = perception.detect_parts(_rgb(obs["images"]["wrist"]), joints, local=True, local_contrast=20)
                goals = planner.recover_shorter_tray_bolt(dets, local, self.fixture, self.evidence)
            try:
                # restack builds a washer-onto-bolt goal from the detections even when the planner has none: not
                # once that washer is placed (u14: a phantom second washer goal after "1/1 placed")
                planned_base = any(g["kind"] == "washer" and g["seat"] is None and isinstance(g.get("on"), dict)
                                   for g in goals)
                if planned_base:     # the planner chose the standing bolt (goal-picture change above it): keep it,
                    goals = [{**g, "alts": [d for d in dets if d is not g["part"] and d is not g["on"]]}
                             if g["kind"] == "washer" else g for g in goals]   # restack would re-pick by shape
                elif goals or not any(g["kind"] == "washer" and g["seat"] is None for g in self.done_goals):
                    goals = skill_washer.restack(text, goals, dets)
            except Exception as exc:
                self._say(f"restack error {exc!r}")
            if not goals and (missing := self._find_unplanned_small_bolt(text, obs, joints, dets)) is not None:
                self._say(f"reacquired small bolt at {self._fmt(missing['part'])} for bore_m16")
                goals = [missing]
            if not goals and (missing := self._find_unplanned_evidence_part(text, obs, joints, dets)) is not None:
                self._say(f"reacquired {missing['kind']} at {self._fmt(missing['part'])} for {missing['seat']}")
                goals = [missing]
            need_more = washer_stack and self.placed < 2
            fixture_missing = (self.placed == 0 and not (self.n_goals and self.placed >= self.n_goals)
                               and "tray" not in text.replace("nearer the tray", ""))
            if not goals and (need_more or fixture_missing):
                if self._try_stack_view(dets):
                    return
            goals = self._goal_copy(goals, dets)                       # goal-copy hook: the planner found nothing
            if washer_stack and not any(g["kind"] == "washer" for g in goals) and \
                    not any(g["kind"] == "washer" and g["seat"] in planner.BORES for g in self.done_goals):
                # "the bolt through the washer": never a bolt into the bare bore while the washer is unseen (a finger
                # can hide it at the first survey, h17 s1-s3) - the stack look / next survey finds it first
                goals = [g for g in goals if not (g["kind"] == "bolt" and g["seat"] in planner.BORES)]
            if not goals and self.fb and self.fb.get("review_goals"):
                # the review found a hole / pocket empty and its part beside it (fallback._reacquire): retry that
                goals = self.fb.pop("review_goals")
                self._say(f"retrying the review's goal(s): {planner.describe(goals)}")
            if self.placed >= MAX_GOALS:
                goals = []
            self.track = [g["part"]["xy"] for g in goals] + self.track[:6]
            if len(goals) > 1 and self.missed and not planner.is_ordered(text):
                goals.sort(key=lambda g: any(math.dist(g["part"]["xy"], m) < 0.05 for m in self.missed))
            # most goals ever planned: a part the re-plan can't find any more still keeps the old fallback path
            self.n_goals = max(self.n_goals or 0, self.placed + len(goals))
            self._say(f"plan ({self.placed}/{self.n_goals} placed): {planner.describe(goals)}")
            if goals:
                self.goal = goals[0]
            if goals and (goals[0]["seat"] != "tray" or self._stand_tray(goals[0])):
                self._plan_seat(goals[0], obs, joints, [g for g in goals[1:] if g["seat"] != "tray"]); return
            later = [g for g in goals[1:] if g["seat"] == "tray" and g["kind"] == "bolt" and g.get("pose") == "standing"]
            if later and self.stand_ly is None and STAND_TRAY == "hole_v2":
                self.stand_ly = -0.085           # the earlier tray part goes to the far +y end of the tray
                self._say("a bolt stands in the tray later: the other part goes to the far end of the tray")
            if goals and STAND_TRAY == "hole_v2" and goals[0].get("pose") == "standing" and goals[0]["kind"] == "bolt" \
                    and skill_hole.run_tray_standing(self, goals[0], obs, joints) is not False:
                return
            if goals and goals[0]["kind"] == "bolt" and skill_hole.near_fixture(self.fixture, goals[0]["part"]) \
                    and skill_hole.run_tray_upright(self, goals[0], obs, joints) is not False:
                return
            if goals:
                self.todo = ["planned"] * len(goals)
                self.target = goals[0]["part"]
                self._say(f"survey: {len(dets)} parts; target {self._fmt(self.target)} -> tray")
                if not self._plan_pick(joints, _rgb(obs["images"]["wrist"])):
                    self._say("no pick plan; holding"); self.phase = "done"; return
                self.attempts += 1
                self.phase = "check"
                return
            if self.n_goals and self.placed >= self.n_goals:
                self.phase = "done"; return
            # the planner found nothing: the previous word-matching path
            if washer_stack:
                self.phase = "done"; return
            if "tray" not in text.replace("nearer the tray", ""):
                self._say(f"no fixture goal ({text[:60]!r})"); fallback.engage(self, obs, joints); return
            # A blind tray guess must not put a fixture goal's part in the tray (an extra part in a goal seat zeroes
            # the attempt). For an all-tray task a wrong guess scores what giving up scores (0), so "the smaller
            # bolt to the tray" still gets its word-matching guess (as in run #179: h11 s1 placed, 0 without it).
            if any(w.seat != "tray" for w in planner.parse_instruction(text)):
                self._say("tray fallback cannot confirm the requested part"); self.phase = "done"; return
            if self.todo is None or "planned" in self.todo:
                self.todo = _kinds(text)[: len(self.todo)] if self.todo else _kinds(text)
            if not self.todo:
                self.phase = "done"; return
            self.target = choose_target([d for d in dets if not fallback._stays(self, d)],
                                        text, self.todo[0], self._tray_xy())
            self._pick_target(text, dets, joints)
        elif self.phase == "wide":                 # goal-copy / whole-table hook
            self._wide_step(obs, joints)
        elif self.phase == "verify":               # goal-copy hook
            self._verify_step(obs, joints)
        elif self.phase == "stack_look":
            if not perception.view_settled(joints, self.look_q, self.placed > 0):
                self._hold(3); return
            rgb = _rgb(obs["images"]["wrist"])
            dets = perception.detect_parts(rgb, joints, local=True, near_fixture=True, local_contrast=20)
            self.measured = self.cands + [d for d in dets if all(math.dist(d["xy"], p["xy"]) > 0.028 for p in self.cands)]
            self._push(motion.joint_path(self._last_q(), perception.SURVEY_Q), 1.0); self._hold(6, 1.0)
            self.phase = "survey"
        elif self.phase == "measure":
            after_release = self.placed > 0 and self.goal is not None and self.goal["seat"] != "tray"
            if self.look_q is not None and not perception.view_settled(joints, self.look_q, after_release):
                self._hold(2); return
            d = self.looks.pop(0)
            near = [z for z in perception.detect_parts(_rgb(obs["images"]["wrist"]), joints)
                    if math.hypot(z["xy"][0] - d["xy"][0], z["xy"][1] - d["xy"][1]) < 0.06]
            if near:
                b = max(near, key=lambda z: z["pixels"])
                length = _joined_length(b, near)
                self._say(f"close-up {[round(v, 3) for v in d['xy']]}: length {d['length']:.3f} -> {length:.3f}")
                # keep the survey's width and hole: a nut standing on a flat (~46-53 x 21-31 mm) must stay nut-like
                # for the planner; the close-up length counts only when the close-up blob itself is bolt-like
                boltlike = length > 0.075 or length > 2.55 * max(b["width"], 1e-3)
                d.update(xy=b["xy"], axis_yaw=b["axis_yaw"], head_yaw=b["head_yaw"], closeup_width=b["width"],
                         **({"length": length} if boltlike else {}))
            if self._next_look():
                return
            self.measured = self.cands
            self.phase = "survey"
        elif self.phase in ("check", "check_lift"):
            if HELD[0] < grip < HELD[1]:
                if self.leaning_pick and self.phase == "check":
                    q = self._last_q()
                    up = motion.cart_path(q, list(geom.gripperframe(q)[:2, 3]) + [CARRY_Z], self.grasp_R)
                    if up is not None:
                        self._push(up, 0.0); self._hold(4, 0.0)
                        self.phase = "check_lift"
                        return
                self._say(f"grasp ok (gripper {grip:.2f}); placing")
                if not self._plan_place():
                    self._say("place plan failed"); self.phase = "done"; return
                self.todo.pop(0); self.attempts = 0; self.blocked = False; self.placed += 1
                if self.todo:                         # e.g. "the bolt and the washer": back to the survey for the next one
                    self._push(motion.joint_path(self._last_q(), perception.SURVEY_Q), 1.0); self._hold(6, 1.0)
                    self.phase = "survey"
                else:
                    self.phase = "done"
            else:
                left = max(1, (self.n_goals or 1) - self.placed)       # 3 tries per goal still to place
                self._say(f"grasp missed (gripper {grip:.2f}); attempt {self.attempts}/{MAX_ATTEMPTS * left}")
                self.blocked = grip >= HELD[1]
                if self.target is not None:
                    self.missed.append(list(self.target["xy"]))
                self._push(motion.joint_path(self._last_q(), perception.SURVEY_Q), 1.0); self._hold(6, 1.0)
                self.phase = "survey" if self.attempts < MAX_ATTEMPTS * left else "done"
        elif self.phase == "skill":
            if hasattr(self.skill, "step"):     # hole skill: an object with step()
                self.skill.step(obs, joints, grip)
            else:                               # pocket skill: a function(policy, obs, joints)
                self.skill(self, obs, joints)
        elif self.phase.startswith("fb_"):
            fallback.step(self, obs, joints)
        else:
            if self._verify_start(obs):            # goal-copy hook: closed loop against the goal picture
                return
            self._hold(CHUNK)

    def act(self, obs: dict[str, Any]) -> dict[str, Any]:
        episode_id, step = obs.get("episode_id"), obs.get("step")
        if self.memo is not None and self.memo[:2] == (episode_id, step):
            return self.memo[2]
        if episode_id != self.episode or step == 0:
            self._reset(episode_id)
            self.mount_offset = _mount_offset(obs["proprio"]["joint_pos"], obs["proprio"].get("ee_quat"))
            self._say(f"wrist mount correction: {math.degrees(self.mount_offset):.1f} deg")
            self.cmd = self._measured_joints(obs)
            if self.mount_offset:
                self.phase = "align"
        if not self.queue:
            try:
                self._step(obs)
            except Exception as exc:  # never crash the episode
                self._say(f"error in {self.phase}: {exc!r}"); self.phase = "done"; self.queue.clear()
        out = self._emit()
        self.memo = (episode_id, step, out)
        return out
