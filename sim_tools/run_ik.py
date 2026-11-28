"""Run the scripted IK pick-and-place in the in-process engine (bolt_to_tray).

    MUJOCO_GL=egl engine/.venv/bin/python sim_tools/run_ik.py --oracle [--seeds 0-15]
    MUJOCO_GL=egl engine/.venv/bin/python sim_tools/run_ik.py --perception [--seeds 0-15]

--oracle feeds the same PickPlan machinery GT part pose + GT fixture pose; --perception
runs the real IKPolicy (detect_scene + seat_targets) on the rendered images. Per-seed:
start state, grasp attempt, placed-in-tray (episode success), score, steps, peak TCP
force. Failure videos (right | wrist) go to ~/rc-work/ik-runs/.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np

BUNDLE = Path(os.environ.get("RC_PACK") or Path(__file__).resolve().parents[2] / "contestant-pack")  # = scripts/pre_submit.py
WORK = Path(os.environ.get("RC_WORK") or Path.home() / "rc-work")  # datasets, labels, captures, runs, weights
ENGINE = BUNDLE / "engine"
sys.path.insert(0, str(ENGINE))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "rc_sdk"))

from rc_engine import cell  # noqa: E402
from rc_engine.schema import JointDelta  # noqa: E402
from rc_engine.tasks.fixture import FIXTURE_SPEC, seats_for  # noqa: E402
from rc_engine.tasks.tabletop import TabletopEnv  # noqa: E402

from policy.ik_policy import IKPolicy, PickPlan  # noqa: E402
from policy.corrector import load_corrector  # noqa: E402
from policy.perception import FIXTURE_HALF  # noqa: E402
from policy import kinematics as kin  # noqa: E402
from sim_tools.ik_geometry import classify, parse_seeds  # noqa: E402

TASK = "bolt_to_tray"


def part_aabb(env, name: str) -> tuple[np.ndarray, np.ndarray]:
    """World AABB corners of a part body's geoms."""
    bid = env.part_body[name]
    lo, hi = np.full(3, 9.), np.full(3, -9.)
    for g in range(env.model.ngeom):
        if env.model.geom_bodyid[g] != bid:
            continue
        c = env.model.geom_aabb[g]
        R = env.data.geom_xmat[g].reshape(3, 3)
        ctr = env.data.geom_xpos[g]
        for sgn in [(a, b, cc) for a in (-1, 1) for b in (-1, 1) for cc in (-1, 1)]:
            p = ctr + R @ (c[:3] + c[3:6] * np.array(sgn))
            lo, hi = np.minimum(lo, p), np.maximum(hi, p)
    return lo, hi


class OraclePolicy(IKPolicy):
    def __init__(self, env, corrector_path=None, only=None) -> None:
        self._oracle_env = env
        self._corrector_path = corrector_path
        self.only = only
        super().__init__()

    def load(self) -> None:
        super().load()
        if self._corrector_path:
            self._corrector = load_corrector(self._corrector_path)

    def _plan_from_scene(self, obs: dict) -> None:
        self.start_state = []
        self._remaining = (["nut", "bolt_hole"] if self._oracle_env.task.task_id ==
                           "bolt_and_nut_to_fixture" else ["tray"])
        if self.only:
            self._remaining = [{"nut": "nut", "bolt": "bolt_hole"}[self.only]]
        self._next_plan(obs)

    def _next_plan(self, obs: dict) -> None:
        self._plan = None
        if not self._remaining:
            return
        skill = self._remaining.pop(0)
        env = self._oracle_env
        name = {"nut": "nut", "bolt_hole": "small_bolt"}.get(skill)
        tp = next(p for p in env.task.parts if p.name == name) if name else env.task.parts[0]
        pos, rot = env.part_pose(tp.name)
        pos = pos - [0.0, 0.0, cell.BASE_Z]
        part = env._parts[tp.name].part
        lo, hi = part_aabb(env, tp.name)
        if skill == "nut":
            state = "flat" if abs(rot[2, 2]) > 0.8 else "on_edge"
            xy = pos[:2]
            yaw = math.atan2(rot[1, 0], rot[0, 0])
            tip_z = lo[2] - cell.BASE_Z + 0.004
        else:
            state, xy, yaw, tip_z = classify(pos, rot, part, hi[2])
            if skill == "tray" and state == "lying" and part.shape == "bolt":
                yaw, tip_z = 0.0, hi[2] - cell.BASE_Z - 0.045
        self.start_state.append((skill, state, tp.name))
        if skill == "nut" and state == "on_edge":
            print("[oracle] skip nut: standing on edge", flush=True)
            return
        if skill == "bolt_hole" and state != "leaning":
            print(f"[oracle] skip bolt_hole: {state} cannot be reoriented", flush=True)
            return
        if state == "washer":
            # Orient the pad-open direction at the nearest clutter part (< 90 mm):
            # the pad sweeps it aside while closing instead of blocking the pinch.
            near = []
            for name in env._parts:
                if name == tp.name:
                    continue
                q, _ = env.part_pose(name)
                near.append((np.linalg.norm((q - pos)[:2]), q))
            near.sort()
            if near and near[0][0] < 0.09:
                d = near[0][1] - pos
                yaw = math.atan2(d[1], d[0])
        fp = env.fixture_pose
        seat_id = {"tray": "tray", "nut": "hex_m30", "bolt_hole": "bore_m16"}[skill]
        seat = seats_for(FIXTURE_SPEC, fp)[seat_id]
        target = np.array([seat.xy[0], seat.xy[1], seat.floor_z - cell.BASE_Z])
        release, release_tilt = self._corrector.place(skill, target)
        has_prior = skill in self._corrector.skills
        thin = state == "washer"
        self._plan = PickPlan(xy, yaw, tip_z, target, thin=thin,
                              tray_yaw=fp.yaw + (math.pi / 2 if skill == "nut" else 0),
                              release_xyz=release if has_prior else None,
                              grasp_tilt=self._corrector.prior(skill, "grasp_tilt_deg") or 0,
                              release_tilt=release_tilt,
                              approach_height=self._corrector.prior(skill, "approach_height") or 0.1,
                              close_grip=0 if thin else (self._corrector.prior(skill, "grasp_opening") or 0),
                              grasp_heading=self._corrector.prior(skill, "grasp_tilt_heading_deg") or 0,
                              release_heading=self._corrector.prior(skill, "release_tilt_heading_deg") or 0,
                              fixture=(np.array([fp.x, fp.y]), fp.yaw, FIXTURE_HALF)
                              if skill != "tray" else None, skill=skill)
        self._grasp_clamps += int(self._plan.tip_z_clamped)
        self._scene = None


def obs_dict(raw, ep: str, step: int, instruction: str, task: str = TASK) -> dict:
    return {"episode_id": ep, "step": step, "task_id": task, "instruction": instruction,
            "images": dict(raw.images),
            "proprio": {"joint_pos": raw.joint_pos, "joint_vel": raw.joint_vel,
                        "gripper": raw.gripper, "ee_pos": raw.ee_pos,
                        "ee_quat": raw.ee_quat}}


def run_episode(env: TabletopEnv, seed: int, policy, record: bool,
                trace: bool = False) -> dict:
    oracle = isinstance(policy, OraclePolicy)
    env.render = not oracle
    raw = env.reset(seed, options={"profile": "public"})
    start_z = {name: float(env.part_pose(name)[0][2]) for name in env.part_body}
    initial_state = None
    if env.task.task_id == "bolt_and_nut_to_fixture":
        initial_state = {"nut": "flat" if env._lying("nut") else "edge",
                         "small_bolt": "lying" if env._lying("small_bolt") else "leaning"}
    ep = f"s{seed}"
    frames = []
    res = None
    phases = []
    grasped = set()
    step_gripper_parts = set()
    max_tracking_error = None
    peak_contacts = None
    fixture_contacts = {}
    step_fixture_contacts = {}
    sample = None
    meter = env._safety
    original_measure = meter.measure

    def measure(data):
        nonlocal sample
        values = original_measure(data)
        best_sample = sample is None or values[0] > sample["tcp_force_n"]
        pairs = {}
        for i in range(data.ncon):
            g1, g2 = map(int, data.contact.geom[i])
            if meter.gripper_geom[g1] == meter.gripper_geom[g2]:
                continue
            other = g1 if meter.gripper_geom[g2] else g2
            part_name = env._geom_part.get(other)
            if part_name is not None:
                step_gripper_parts.add(part_name)
            bodies = [mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_BODY,
                                        int(env.model.geom_bodyid[g])) or "" for g in (g1, g2)]
            names = [mujoco.mj_id2name(env.model, mujoco.mjtObj.mjOBJ_GEOM, g)
                     or f"{body}#{g}" for g, body in zip((g1, g2), bodies)]
            key = " | ".join(names)
            fixture_pad = any(b.startswith(("gripper/left_", "gripper/right_")) for b in bodies) and any(
                n.startswith("fixture_") for n in names)
            if best_sample or fixture_pad:
                force = np.zeros(6)
                mujoco.mj_contactForce(env.model, data, i, force)
                normal = abs(float(force[0]))
                if fixture_pad:
                    step_fixture_contacts[key] = max(step_fixture_contacts.get(key, 0), normal)
                if best_sample:
                    pairs[key] = pairs.get(key, 0.0) + normal
        if best_sample:
            sample = {"tcp_force_n": values[0], "pairs_normal_n": pairs}
        return values
    meter.measure = measure
    for _ in range(env.spec.episode_length):
        action = policy.act(obs_dict(raw, ep, env.step_count, env.episode.instruction, env.task.task_id))
        for a in action["actions"]:
            sample = None
            step_fixture_contacts.clear()
            step_gripper_parts.clear()
            old_peak = env.safety_peaks["tcp_force_n"]
            if oracle and record:
                env.render = (env.step_count + 1) % 4 == 0
            res = env.step(JointDelta(tuple(a["values"]), a["gripper"]))
            raw = res.obs
            phase = "hold" if policy._fail or policy._plan is None else policy._active_phase
            skill = policy._active_skill
            if not phases or (phases[-1]["skill"], phases[-1]["phase"]) != (skill, phase):
                phases.append({"skill": skill, "phase": phase, "first_step": env.step_count,
                               "steps": 0,
                               "part_positions_world": {name: env.part_pose(name)[0].tolist()
                                                        for name in env.part_body}})
            phases[-1]["steps"] += 1
            if phase in ("lift", "move", "lower"):
                for name in step_gripper_parts:
                    if env.part_pose(name)[0][2] >= start_z[name] + 0.01:
                        grasped.add(name)
            for pair, normal in step_fixture_contacts.items():
                key = f"{skill}:{phase}"
                summary = fixture_contacts.setdefault(key, {}).setdefault(
                    pair, {"first_step": env.step_count, "last_step": env.step_count,
                           "steps": 0, "peak_normal_n": 0.0})
                summary["last_step"] = env.step_count
                summary["steps"] += 1
                summary["peak_normal_n"] = max(summary["peak_normal_n"], normal)
            if env.safety_peaks["tcp_force_n"] > old_peak and sample is not None:
                peak_contacts = {"step": env.step_count, "skill": skill, "phase": phase,
                                 "mean_tcp_force_n": env.safety_peaks["tcp_force_n"],
                                 "peak_substep": sample}
            if skill == "bolt_hole" and phase in (
                    "pregrasp", "descend", "settle_descend", "settle_close") and policy._plan:
                target_pose = kin.fk_gripper(env.target)
                actual_pose = kin.fk_gripper(np.asarray(raw.joint_pos))
                target_tip = target_pose[:3, 3] + 0.108 * target_pose[:3, 2]
                actual_tip = actual_pose[:3, 3] + 0.108 * actual_pose[:3, 2]
                grasp_tip = np.r_[policy._plan.xy, policy._plan.tip_z]
                if np.linalg.norm(target_tip - grasp_tip) <= 0.05:
                    err = float(np.linalg.norm(target_tip - actual_tip))
                    max_tracking_error = max(err, max_tracking_error or 0.0)
            if record and raw.images:
                frame = np.concatenate([raw.images["right"], raw.images["wrist"]], axis=1)
                ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                if not ok:
                    raise RuntimeError("cannot encode video frame")
                frames.append(encoded)
            if trace and env.step_count % 10 == 0:
                tp = env.task.parts[0]
                pp, _ = env.part_pose(tp.name)
                ph = policy._plan.phase if policy._plan else "-"
                print(f"    t{env.step_count:4} ph={ph:9} ee={np.round(raw.ee_pos,3)} "
                      f"grip={raw.gripper:.2f} part={np.round(pp,3)}", flush=True)
            if res.done:
                break
        if res is not None and res.done:
            break
    peaks = (res.limits or {}).get("safety_peaks", {}) if res else {}
    stop = (res.limits or {}).get("protective_stop") if res else None
    reason = "success" if res and res.success else (
        f"protective_stop:{stop['limit']}" if stop else (
            "time_limit" if res and res.done else "runner_budget"))
    goals = {}
    for state in env.last_eval.goals if env.last_eval else []:
        measurements = env.goal_measures(state.goal)
        goals[state.goal.part] = {
            "met": state.met, "pose_ok": state.pose_ok, "released": state.released,
            "at_rest": state.at_rest, "distance_m": state.distance,
            "quality_limit": state.quality_limit,
            "measurements": None if measurements is None else [
                {"label": m.label, "error": m.err, "tolerance": m.tol} for m in measurements]}
    tip_in_bore = None
    if "small_bolt" in env.part_body and "bore_m16" in env.seats:
        points = env.bolt_points("small_bolt")
        seat = env.seats["bore_m16"]
        tip_in_bore = bool(points["head"][2] > points["tip"][2] and
                           np.linalg.norm(points["tip"][:2] - seat.xy) <= seat.diameter / 2 and
                           seat.floor_z - 0.003 <= points["tip"][2] <= seat.top_z)
    return {"seed": seed, "success": bool(res and res.success),
            "score": round(res.score if res else 0.0, 2),
            "steps": env.step_count, "tcp_force": round(peaks.get("tcp_force_n", 0.0), 1),
            "fail": policy._fail, "frames": frames,
            "failure_detail": policy._plan.failure_detail if policy._plan else None,
            "done": bool(res and res.done), "end_reason": reason,
            "start_state": getattr(policy, "start_state", None), "goals": goals,
            "initial_state": initial_state,
            "phases": phases, "peak_contacts": peak_contacts,
            "grasped_parts": sorted(grasped), "bolt_tip_in_bore": tip_in_bore,
            "grasp_height_clamps": policy._grasp_clamps,
            "close_height_clamps": policy._close_clamps,
            "pad_fixture_contacts": fixture_contacts,
            "bolt_final_descent_max_tracking_error_m": max_tracking_error}


def write_video(path: Path, frames: list[np.ndarray], fps: int = 5) -> None:
    if not frames:
        raise ValueError("cannot create video without frames")
    path.parent.mkdir(parents=True, exist_ok=True)
    first = cv2.imdecode(frames[0], cv2.IMREAD_COLOR)
    h, w = first.shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not vw.isOpened():
        raise RuntimeError(f"cannot create video: {path}")
    for f in frames:
        vw.write(cv2.imdecode(f, cv2.IMREAD_COLOR))
    vw.release()


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--oracle", action="store_true")
    g.add_argument("--perception", action="store_true")
    ap.add_argument("--seeds", default="0-15")
    ap.add_argument("--task", choices=("bolt_to_tray", "bolt_and_nut_to_fixture"), default=TASK)
    ap.add_argument("--corrector", help="corrector JSON file or weights directory")
    ap.add_argument("--only", choices=("nut", "bolt"), help="attempt one fixture skill in oracle mode")
    ap.add_argument("--videos", type=int, default=16)
    ap.add_argument("--trace", action="store_true")
    args = ap.parse_args()
    if args.only and (not args.oracle or args.task != "bolt_and_nut_to_fixture"):
        ap.error("--only requires --oracle --task bolt_and_nut_to_fixture")
    try:
        seeds = parse_seeds(args.seeds)
    except ValueError as exc:
        ap.error(f"invalid --seeds: {exc}")
    mode = "oracle" if args.oracle else "perception"
    root = WORK / "ik-runs"
    out_dir = root / mode
    if args.task != TASK:
        out_dir = out_dir / args.task
    if args.only:
        out_dir = out_dir / f"only_{args.only}"

    rows, vids = [], 0
    for seed in seeds:
        # Fresh env per seed: keeps each episode's MjData/solver state independent.
        env = TabletopEnv(args.task)
        env.configure_episode("three_view", None, None)
        if args.oracle:
            policy = OraclePolicy(env, args.corrector, args.only)
        else:
            policy = IKPolicy()
            if args.corrector:
                os.environ["RC_WEIGHTS_DIR"] = args.corrector
        policy.load()
        want_video = vids < args.videos
        r = run_episode(env, seed, policy, record=want_video, trace=args.trace)
        state = getattr(policy, "start_state", None)
        goal = {"nut": "nut", "bolt": "small_bolt"}.get(args.only)
        placed = r["goals"].get(goal, {}).get("met", False) if goal else r["success"]
        if not placed and want_video:
            write_video(out_dir / f"fail_{mode}_s{seed}.mp4", r["frames"],
                        fps=5 if args.oracle else 20)
            r["video"] = str(out_dir / f"fail_{mode}_s{seed}.mp4")
            vids += 1
        r.pop("frames")
        rows.append(r)
        goal_status = {name: value["met"] for name, value in r["goals"].items()}
        print(f"seed {seed:2} initial={r['initial_state']} state={state} "
              f"success={r['success']} score={r['score']:6.2f} "
              f"steps={r['steps']:4} tcp={r['tcp_force']:6.1f}N "
              f"end={r['end_reason']} fail={r['fail']} goals={goal_status}", flush=True)

    goal = {"nut": "nut", "bolt": "small_bolt"}.get(args.only)
    n_ok = sum(r["goals"].get(goal, {}).get("met", False) if goal else r["success"] for r in rows)
    label = f"{mode} {args.only}" if args.only else mode
    print(f"\n{label}: placed {n_ok}/{len(rows)}, mean score "
          f"{np.mean([r['score'] for r in rows]):.2f}, "
          f"max TCP {max(r['tcp_force'] for r in rows)}N")
    print(f"grasp height clamps: {sum(r['grasp_height_clamps'] for r in rows)}")
    print(f"thin-close height clamps: {sum(r['close_height_clamps'] for r in rows)}")
    if args.task == "bolt_and_nut_to_fixture" and args.oracle:
        for part, attemptable in (("nut", "flat"), ("small_bolt", "leaning")):
            if args.only and part != {"nut": "nut", "bolt": "small_bolt"}[args.only]:
                continue
            eligible = [r for r in rows if r["initial_state"][part] == attemptable]
            placed = sum(r["goals"].get(part, {}).get("met", False) for r in eligible)
            print(f"{part}: {placed}/{len(eligible)} {attemptable} starts placed")
    suffix = "" if args.task == TASK else f"_{args.task}"
    suffix += f"_only_{args.only}" if args.only else ""
    (root / f"summary_{mode}{suffix}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
