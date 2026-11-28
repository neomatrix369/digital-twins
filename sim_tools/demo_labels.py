"""Grasp / release labels from the cleaned real demos (w3joe/reality-check-dataset @ v3.0).

    ~/rc-work/venv/bin/python sim_tools/demo_labels.py [--root ~/rc-work/datasets/reality-check-dataset]

For every kept episode, forward kinematics (policy/kinematics.py: the sim joints are the real joints, KSI-023)
turns observation.state into gripperframe poses, and the gripper command finds two events:
  grasp    first frame whose gripper action stays < 0.5 for >= 10 frames
  release  first later frame whose gripper action rises > 0.5
Labels: grasp pose (xyz, finger-opening yaw mod pi, tool tilt from straight down), approach height 1 s before
the grasp, the gripper opening reached 15 frames after closing, and the release pose relative to the nearest
nominal seat of the episode's skill (the real fixture stands at the sim's nominal pose, RULES.md).
Writes ~/rc-work/labels/labels.json and prints the sanity gates.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

WORK = Path(os.environ.get("RC_WORK") or Path.home() / "rc-work")  # datasets, labels, captures, runs, weights

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from policy import kinematics as kin  # noqa: E402
from policy.perception import FIXTURE_XY, FIXTURE_YAW, ROI_X, ROI_Y, Scene, seat_targets  # noqa: E402

# 0-based episode_index, as the Hugging Face viewer numbers them (viewer "episode_66" = index 66 = the 67th).
FAILED_EPISODES = {
    66: "failed to pick up the part (tray)",
    33: "failed to pick up the nut",
    42: "failed to pick up the nut",
    46: "bolt not inserted in the hole",
    48: "bolt not inserted in the hole",
    51: "bolt not inserted in the hole",
    56: "bolt not inserted in the hole",
    88: "bolt not inserted in the hole",
}
FPS = 20
CLOSE, HOLD, SETTLE, APPROACH = 0.5, 10, 15, FPS
SEAT_FAMILY = {"tray": ("tray",), "nut": ("hex_",), "bolt_hole": ("bore_",)}


def skill_of(task: str) -> str:
    t = task.lower()
    if "tray" in t:
        return "tray"
    if "nut" in t:
        return "nut"
    if "hole" in t:
        return "bolt_hole"
    raise ValueError(f"unknown task: {task}")


TIP_OFFSET = 0.108  # gripperframe site -> open fingertips along approach (policy/ik_policy.py)
TRAY_INNER_LOCAL = ((-0.121, -0.026), (-0.111, 0.111))  # fixture_v3.json tray inner_x / inner_y, metres


def in_tray(xy: np.ndarray) -> bool:
    c, s = math.cos(FIXTURE_YAW), math.sin(FIXTURE_YAW)
    dx, dy = xy[0] - FIXTURE_XY[0], xy[1] - FIXTURE_XY[1]
    lx, ly = c * dx + s * dy, -s * dx + c * dy
    (x0, x1), (y0, y1) = TRAY_INNER_LOCAL
    return x0 <= lx <= x1 and y0 <= ly <= y1


def pose_label(q: np.ndarray) -> dict:
    """Fingertip point (site + TIP_OFFSET along approach): at ~40 deg tool tilt the site sits ~7 cm
    sideways of the fingers, so the site is the wrong point for where the part is."""
    T = kin.fk_gripper(q)
    y, z = T[:3, 1], T[:3, 2]
    return {"xyz": (T[:3, 3] + TIP_OFFSET * z).round(4).tolist(),
            "site_xyz": T[:3, 3].round(4).tolist(),
            "yaw": round(math.atan2(y[1], y[0]) % math.pi, 4),
            "tilt_deg": round(math.degrees(math.acos(float(np.clip(-z[2], -1, 1)))), 1)}


def episode_labels(ep: pd.DataFrame, skill: str, seats: dict[str, np.ndarray]) -> dict:
    ep = ep.sort_values("frame_index")
    q = np.stack(ep["observation.state"].to_numpy())
    cmd = np.stack(ep["action"].to_numpy())[:, 6]
    n = len(ep)
    out: dict = {"length": n, "flags": [], "grip_cmd_start": round(float(cmd[0]), 3)}
    if cmd[0] < CLOSE:
        out["flags"].append("starts_closed")
    closed = cmd < CLOSE
    g = next((t for t in range(n - HOLD + 1) if closed[t:t + HOLD].all()), None)
    if g is None:
        out["flags"].append("no_grasp")
        return out
    out["grasp_frame"] = g
    out["grasp"] = pose_label(q[g, :6])
    out["grasp_opening"] = round(float(q[min(g + SETTLE, n - 1), 6]), 4)
    Ta = kin.fk_gripper(q[max(g - APPROACH, 0), :6])
    out["approach_z"] = round(float(Ta[2, 3] + TIP_OFFSET * Ta[2, 2]), 4)
    r = next((t for t in range(g + HOLD, n) if cmd[t] > CLOSE), None)
    if r is None:
        out["flags"].append("no_release")
        return out
    out["release_frame"] = r
    out["release"] = pose_label(q[r, :6])
    xy = np.array(out["release"]["xyz"][:2])
    fam = [k for k in seats if k.startswith(SEAT_FAMILY[skill])]
    near = min(fam, key=lambda k: np.linalg.norm(seats[k][:2] - xy))
    out["release_seat"] = near
    out["release_offset_xy"] = (xy - seats[near][:2]).round(4).tolist()
    out["release_dist_cm"] = round(100 * float(np.linalg.norm(xy - seats[near][:2])), 2)
    out["release_height_above_seat"] = round(out["release"]["xyz"][2] - float(seats[near][2]), 4)
    if skill == "tray":
        out["release_in_tray"] = bool(in_tray(xy))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(WORK / "datasets" / "reality-check-dataset"))
    ap.add_argument("--out", default=str(WORK / "labels" / "labels.json"))
    args = ap.parse_args()
    root = Path(args.root)
    frames = pd.concat(pd.read_parquet(p) for p in sorted((root / "data").rglob("*.parquet")))
    tasks = pd.read_parquet(root / "meta" / "tasks.parquet")
    task_of = {int(i): str(t) for t, i in zip(tasks.index, tasks["task_index"])}
    seats = seat_targets(Scene([], np.array(FIXTURE_XY), FIXTURE_YAW, {}))

    eps = sorted(int(e) for e in frames["episode_index"].unique())
    assert eps == list(range(90)), f"expected episode_index 0..89, got {eps[:3]}..{eps[-3:]} ({len(eps)})"
    labels = []
    for e in eps:
        if e in FAILED_EPISODES:
            continue
        ep = frames[frames["episode_index"] == e]
        task = task_of[int(ep["task_index"].iloc[0])]
        lab = {"episode": e, "task": task, "skill": skill_of(task)}
        lab.update(episode_labels(ep, lab["skill"], seats))
        labels.append(lab)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"failed_episodes": FAILED_EPISODES, "labels": labels}, indent=1))
    print(f"{len(labels)} episodes kept (expected 82) -> {args.out}")

    for skill in SEAT_FAMILY:
        L = [x for x in labels if x["skill"] == skill]
        ok = [x for x in L if "grasp" in x]
        rel = [x for x in ok if "release" in x]
        print(f"\n== {skill}: {len(L)} episodes, grasp found {len(ok)}, release found {len(rel)}")
        flagged = [(x["episode"], x["flags"]) for x in L if x["flags"]]
        if flagged:
            print(f"   flags: {flagged}")
        if not ok:
            continue
        gx = np.array([x["grasp"]["xyz"] for x in ok])
        in_roi = [(ROI_X[0] <= p[0] <= ROI_X[1]) and (ROI_Y[0] <= p[1] <= ROI_Y[1]) for p in gx]
        out_roi = [x["episode"] for x, i in zip(ok, in_roi) if not i]
        print(f"   gate grasp-in-spawn-area: {sum(in_roi)}/{len(ok)}" + (f"  outside: {out_roi}" if out_roi else ""))
        print(f"   grasp fingertip x {gx[:, 0].min():.3f}..{gx[:, 0].max():.3f}, y {gx[:, 1].min():.3f}..{gx[:, 1].max():.3f}")
        tilt = np.array([x["grasp"]["tilt_deg"] for x in ok])
        tip_z = gx[:, 2] - kin.TABLE_Z
        print(f"   grasp tilt from vertical deg: median {np.median(tilt):.1f}, p10 {np.percentile(tilt, 10):.1f}, "
              f"p90 {np.percentile(tilt, 90):.1f}")
        print(f"   fingertip height above table cm: median {100 * np.median(tip_z):.1f} "
              f"(p10 {100 * np.percentile(tip_z, 10):.1f}, p90 {100 * np.percentile(tip_z, 90):.1f})")
        op = np.array([x["grasp_opening"] for x in ok])
        print(f"   gripper opening after close: median {np.median(op):.3f} (min {op.min():.3f}, max {op.max():.3f})")
        appr = np.array([x["approach_z"] for x in ok]) - gx[:, 2]
        print(f"   approach height above grasp (1 s before) cm: median {100 * np.median(appr):.1f}")
        if rel:
            d = np.array([x["release_dist_cm"] for x in rel])
            seats_hit = pd.Series([x["release_seat"] for x in rel]).value_counts().to_dict()
            if skill == "tray":
                inside = [x["release_in_tray"] for x in rel]
                print(f"   gate release-inside-tray: {sum(inside)}/{len(rel)} -> "
                      f"{'PASS' if sum(inside) >= 0.9 * len(rel) else 'FAIL'} (median {np.median(d):.2f} cm from centre)")
            else:
                print(f"   gate release-near-seat: median {np.median(d):.2f} cm (p90 {np.percentile(d, 90):.2f}, "
                      f"max {d.max():.2f}) seats {seats_hit} -> {'PASS' if np.median(d) <= 2.0 else 'FAIL'}")
            h = np.array([x["release_height_above_seat"] for x in rel])
            rt = np.array([x["release"]["tilt_deg"] for x in rel])
            print(f"   release site height above seat floor cm: median {100 * np.median(h):.1f}; "
                  f"release tilt deg median {np.median(rt):.1f}")


if __name__ == "__main__":
    main()
