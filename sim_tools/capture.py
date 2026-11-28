"""Capture step-0 observations + ground truth from the sim, running the engine in-process.

Dev tool only; nothing in the judged image imports this. Runs the bundle's own engine
(engine/rc_engine) with its own venv so part poses, fixture pose and jittered camera poses
come straight out of MjData.

    cd engine && uv sync                       # once, in the practice bundle
    MUJOCO_GL=egl engine/.venv/bin/python sim_tools/capture.py [--seeds 0-7] [--out ~/rc-work/captures]

Per episode (both public tasks x seeds) writes <out>/<task>/seed<k>/:
    obs_{wrist,left,right}.png, goal_{wrist,left,right}.png, meta.json
meta.json carries the instruction, GT pose of every part (task parts + active clutter),
the fixture pose, and NOMINAL + ACTUAL (jittered) camera intrinsics/extrinsics, all in the
UR base_link frame the policy observes.

--check hits the running container on :8090 for one seed and prints the max |pixel| diff
between in-process renders and the container's JPEGs (the wire format is JPEG q90, so we
compare after JPEG-encoding ours the same way).
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np

# The bundle's engine dir must be importable. Pass --engine or keep this default.
BUNDLE = Path(os.environ.get("RC_PACK") or Path(__file__).resolve().parents[2] / "contestant-pack")  # = scripts/pre_submit.py
WORK = Path(os.environ.get("RC_WORK") or Path.home() / "rc-work")  # datasets, labels, captures, runs, weights
ENGINE = BUNDLE / "engine"
if str(ENGINE) not in sys.path:
    sys.path.insert(0, str(ENGINE))

from rc_engine import cell  # noqa: E402
from rc_engine.tasks.fixture import FIXTURE_SPEC, seats_for  # noqa: E402
from rc_engine.tasks.tabletop import TabletopEnv  # noqa: E402

TASKS = ("bolt_to_tray", "bolt_and_nut_to_fixture")
VIEWS = ("wrist", "left", "right")


def cam_K(fovy_deg: float, w: int = 640, h: int = 360) -> np.ndarray:
    fy = 0.5 * h / np.tan(np.radians(0.5 * fovy_deg))
    return np.array([[fy, 0.0, 0.5 * w], [0.0, fy, 0.5 * h], [0.0, 0.0, 1.0]])


def quat_mat(q: np.ndarray) -> np.ndarray:
    import mujoco
    m = np.empty(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)


def T_base(pos_world: np.ndarray, quat: np.ndarray) -> np.ndarray:
    """World (pos, quat) -> 4x4 base_link frame (world xy = base xy, z shifted by BASE_Z)."""
    T = np.eye(4)
    T[:3, :3] = quat_mat(quat)
    T[:3, 3] = np.asarray(pos_world, float) - [0.0, 0.0, cell.BASE_Z]
    return T


def cameras(env: TabletopEnv) -> dict:
    """Actual (post-jitter) and nominal extrinsics. Side cams: model cam_pos/quat (world).
    Wrist: body-mounted, so read the world pose out of the data after reset."""
    m, d = env.model, env.data
    nom_pos, nom_quat, nom_fovy = env._camera_base
    out = {}
    for name in VIEWS:
        idx = m.camera(name).id
        if name == "wrist":
            # m.cam_pos is body-relative; mj_camlight filled world cam_xpos/cam_xmat.
            pos, mat = d.cam_xpos[idx].copy(), d.cam_xmat[idx].reshape(3, 3).copy()
            actual = nominal = np.eye(4)
            actual[:3, :3] = mat
            actual[:3, 3] = pos - [0.0, 0.0, cell.BASE_Z]
            nominal = actual.copy()
            fovy = float(m.cam_fovy[idx])
            out[name] = {"fovy": fovy, "actual": actual.tolist(), "nominal": nominal.tolist(),
                         "K": cam_K(fovy).tolist()}
        else:
            actual = T_base(m.cam_pos[idx], m.cam_quat[idx])
            nominal = T_base(nom_pos[idx], nom_quat[idx])
            fovy = float(m.cam_fovy[idx])
            out[name] = {"fovy": fovy, "nominal_fovy": float(nom_fovy[idx]),
                         "actual": actual.tolist(), "nominal": nominal.tolist(),
                         "K": cam_K(fovy).tolist(), "K_nominal": cam_K(nom_fovy[idx]).tolist()}
    return out


def part_dims(part) -> dict:
    return {"part_id": part.part_id, "shape": part.shape, "across_flats": part.across_flats,
            "thickness": part.thickness, "hole": part.hole, "outer_diameter": part.outer_diameter,
            "diameter": part.diameter, "length": part.length, "head_height": part.head_height,
            "lying_radius": part.lying_radius, "footprint": part.footprint}


def capture(task_id: str, seed: int, out: Path, envs: dict) -> dict:
    env = envs.setdefault(task_id, TabletopEnv(task_id))
    env.configure_episode("three_view", None, None)
    raw = env.reset(seed, options={"profile": "public"})

    ep_dir = out / task_id / f"seed{seed}"
    ep_dir.mkdir(parents=True, exist_ok=True)
    from PIL import Image
    for name, img in raw.images.items():
        Image.fromarray(img).save(ep_dir / f"obs_{name}.png")
    for name, img in env.episode_goal.frames().items():
        Image.fromarray(img).save(ep_dir / f"goal_{name}.png")

    fp = env.fixture_pose
    parts = []
    names = [tp.name for tp in env.task.parts] + [n for n in env.active_clutter if n not in
                                                {tp.name for tp in env.task.parts}]
    for name in names:
        pos, mat = env.part_pose(name)
        tp = env._parts[name]
        parts.append({"name": name, "kind": "task" if name in {p.name for p in env.task.parts} else "clutter",
                      **part_dims(tp.part),
                      "pos_base": (pos - [0.0, 0.0, cell.BASE_Z]).tolist(),
                      "rot_base": mat.tolist()})
    # GT seat poses for THIS episode's fixture pose (world xy == base xy; z -> base frame).
    seats = seats_for(FIXTURE_SPEC, fp)
    meta = {"task_id": task_id, "seed": seed, "variant": env.variant,
            "instruction": env.episode.instruction, "fixture": {"x": fp.x, "y": fp.y, "yaw": fp.yaw},
            "cameras": cameras(env), "parts": parts,
            "goals": [{"part": g.part, "seat": g.seat, "on": g.on} for g in env.task.goals],
            "seats": {sid: {"xy": list(s.xy), "z_base": s.floor_z - cell.BASE_Z,
                            "kind": s.kind, "intended_part": s.intended_part}
                      for sid, s in seats.items()}}
    (ep_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"{task_id} seed {seed}: {len(parts)} parts, instruction: {meta['instruction']!r}", flush=True)
    return meta


def check_container(task_id: str, seed: int, out: Path) -> None:
    """Compare in-process PNGs with the running container's /reset JPEGs for the same seed."""
    body = json.dumps({"task_id": task_id, "seed": seed, "camera_configuration": "three_view",
                       "options": {"profile": "public"}}).encode()
    req = urllib.request.Request("http://127.0.0.1:8090/reset", data=body,
                                 headers={"Content-Type": "application/json"})
    payload = json.loads(urllib.request.urlopen(req, timeout=120).read())["observation"]
    from PIL import Image
    for name in VIEWS:
        remote = np.asarray(Image.open(io.BytesIO(base64.b64decode(payload["images"][name]))))
        # Same wire path locally: JPEG q90 of the in-process frame, decoded.
        buf = io.BytesIO()
        Image.open(out / task_id / f"seed{seed}" / f"obs_{name}.png").save(buf, format="JPEG", quality=90)
        local = np.asarray(Image.open(buf))
        diff = np.abs(remote.astype(int) - local.astype(int))
        print(f"  {name}: max abs diff {diff.max()} mean {diff.mean():.3f} "
              f"(remote {remote.shape}, local {local.shape})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(WORK / "captures"))
    ap.add_argument("--seeds", default="0-7")
    ap.add_argument("--check", action="store_true", help="pixel-compare seed 0 of task 1 vs the container")
    args = ap.parse_args()
    lo, hi = (int(v) for v in args.seeds.split("-"))
    seeds = range(lo, hi + 1)
    out = Path(args.out).expanduser()

    envs: dict[str, TabletopEnv] = {}
    for task_id in TASKS:
        for seed in seeds:
            capture(task_id, seed, out, envs)
    if args.check:
        print("container pixel check (JPEG q90 both sides):", flush=True)
        check_container(TASKS[0], seeds.start, out)
        check_container(TASKS[1], seeds.start, out)


if __name__ == "__main__":
    main()
