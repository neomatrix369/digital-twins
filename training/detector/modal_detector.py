"""Part detector for the scripted policy: sim dataset generation and YOLO training on Modal.

The policy's classic detector finds parts well but misreads them: from the survey camera a leaning M24 bolt reads as
a nut (9/10 in a ground-truth check), standing bolts as nuts or slivers, and sizes from survey footprints are
noisy. This trains a small YOLO on exactly the views the policy uses, labelled from the simulator:

  gen   For each (task, seed) of the hidden-style suite + public tasks (train seeds 100+, val seeds 1000+): reset the
        engine, move the arm slowly to the survey pose, the two whole-table views (perception_wide) and up to two
        close-up looks over parts, and at each view save the wrist image (JPEG q90, as /act sends it) with YOLO boxes
        from a MuJoCo segmentation render of the same camera and state (pixel-exact, occlusion-aware).
  train Ultralytics (the judged image's 8.4.216) on an L40S; best.pt + metrics on the Volume `rc-detector`.

    modal run training/detector/modal_detector.py::gen --seeds 100-249 --val-seeds 1000-1029
    modal run --detach training/detector/modal_detector.py::train --epochs 40
    modal volume get rc-detector runs/<name>/weights/best.pt ./best.pt

Classes (CLASSES): bolt M16/M24/M30 lying-or-leaning vs standing, nuts M12-M36, washers M12-M33.
"""
from __future__ import annotations

import io
import json
import math
import os
import sys
import time
from pathlib import Path

import modal

HERE = Path(__file__).resolve()
REPO = HERE.parents[2] if len(HERE.parents) > 2 else HERE.parent
VOL = "/data"
CLASSES = ["bolt_m16", "bolt_m24", "bolt_m30", "bolt_m16_up", "bolt_m24_up", "bolt_m30_up",
           "nut_m12", "nut_m16", "nut_m20", "nut_m24", "nut_m30", "nut_m36",
           "washer_m12", "washer_m16", "washer_m20", "washer_m33"]
MIN_PIXELS = 40
STEP = 0.02           # rad per control step while moving between views (slow: no protective stop)
SETTLE = 10           # held steps before a view is captured
LOOK_Z = 0.22         # close-up height (policy.scripted.policy.LOOK_Z)

if modal.is_local():
    sys.path.insert(0, str(REPO / "training" / "scripts"))
    import scripted_eval as se  # noqa: E402
    ENGINE = se.default_engine(REPO, Path.home() / ".cache" / "rc_scripted_eval")
    IGNORE = ["**/.git", "**/.git/**", "**/__pycache__/**", "eval/runs/**", "**/*.mp4", "**/*.parquet",
              "**/*.safetensors", "training/vlm/**"]
    gen_image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("libegl1", "libgl1", "libgles2", "libegl-mesa0", "libgl1-mesa-dri")
        .pip_install("mujoco==4.0.1", "numpy==2.2.6", "pillow==13.0.0", "scipy==1.18.1",
                     "opencv-contrib-python-headless==4.13.0.92")
        .env({"MUJOCO_GL": "egl", "LP_NUM_THREADS": "2", "PYTHONUNBUFFERED": "1"})
        .add_local_dir(str(ENGINE), "/engine", ignore=IGNORE)
        .add_local_dir(str(REPO), "/policy", ignore=IGNORE)
    )
else:
    gen_image = modal.Image.debian_slim(python_version="3.12")
train_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("libgl1", "libglib2.0-0")
    .pip_install("ultralytics==8.4.216")
    .env({"YOLO_CONFIG_DIR": "/tmp/yolo", "PYTHONUNBUFFERED": "1"})
)
app = modal.App("rc-part-detector")
vol = modal.Volume.from_name("rc-detector", create_if_missing=True)


def _class_of(part_id: str, rot) -> int | None:
    """part id (bolt_m24x70, nut_m30, washer_m33) + pose -> class index; None for anything else."""
    kind, size = part_id.split("_")[0], part_id.split("_")[1].split("x")[0]
    if kind == "bolt":
        standing = abs(float(rot[2][0])) > math.cos(math.radians(10))   # bolt axis = body x
        name = f"bolt_{size}" + ("_up" if standing else "")
    else:
        name = f"{kind}_{size}"
    return CLASSES.index(name) if name in CLASSES else None


@app.function(image=gen_image, cpu=2.0, memory=4096, timeout=40 * 60, volumes={VOL: vol}, max_containers=150)
def gen_chunk(jobs: list[dict], split: str) -> dict:
    import numpy as np
    import mujoco
    from PIL import Image
    for p in ("/policy/rc_sdk", "/policy", "/engine", "/policy/training/scripts"):
        sys.path.insert(0, p)
    import scripted_eval as se
    from rc_engine.schema import parse_action
    from policy.scripted import geom, ik, perception, perception_wide
    from policy.safety import inside

    out_img, out_lab = Path(VOL) / "data" / split / "images", Path(VOL) / "data" / split / "labels"
    out_img.mkdir(parents=True, exist_ok=True); out_lab.mkdir(parents=True, exist_ok=True)
    stats = {"images": 0, "boxes": 0, "episodes": 0, "errors": [], "per_class": [0] * len(CLASSES)}
    extra = perception_wide.extra_views()
    for job in jobs:
        env = None
        try:
            env = se._make_env(job["task"], Path("/policy/eval/hidden_suite"))
            env.configure_episode("three_view", None, None)
            raw = env.reset(job["seed"], options={"profile": job["profile"]})
            cmd = np.asarray(raw.joint_pos, float).copy()
            wrist = next(c for c in env.spec.cameras if c.name == "wrist")
            seg_r = mujoco.Renderer(env.model, wrist.height, wrist.width)
            seg_r.enable_segmentation_rendering()
            state = {"obs": raw, "stopped": False}

            def drive(target):
                nonlocal cmd
                target = np.asarray(target, float)
                acts = []
                while np.abs(target - cmd).max() > 1e-6:
                    d = np.clip(target - cmd, -STEP, STEP)
                    cmd = cmd + d
                    acts.append({"type": "joint_delta", "values": [float(v) for v in d], "gripper": 1.0})
                acts += [{"type": "joint_delta", "values": [0.0] * 6, "gripper": 1.0}] * SETTLE
                for i, a in enumerate(acts):
                    env.render = i == len(acts) - 1
                    res = env.step(parse_action(a)[0])
                    if (res.limits or {}).get("protective_stop") or res.done:
                        state["stopped"] = True
                        return False
                state["obs"] = res.obs
                return True

            def capture(view: str):
                rgb = np.asarray(state["obs"].images["wrist"])
                seg_r.update_scene(env.data, camera="wrist")
                seg = seg_r.render()
                gid = np.where(seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM), seg[..., 0], -1)
                lines = []
                for name, part in env._parts.items():
                    geoms = [g for g, n in env._geom_part.items() if n == name]
                    mask = np.isin(gid, geoms)
                    if int(mask.sum()) < MIN_PIXELS:
                        continue
                    _pos, rot = env.part_pose(name)
                    c = _class_of(part.part.part_id, rot)
                    if c is None:
                        continue
                    ys, xs = np.nonzero(mask)
                    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
                    if x1 - x0 < 4 or y1 - y0 < 4:
                        continue
                    H, W = mask.shape
                    lines.append(f"{c} {(x0 + x1) / 2 / W:.6f} {(y0 + y1) / 2 / H:.6f} {(x1 - x0) / W:.6f} {(y1 - y0) / H:.6f}")
                    stats["per_class"][c] += 1
                stem = f"{job['task']}__s{job['seed']}__{view}"
                buf = io.BytesIO(); Image.fromarray(rgb).save(buf, "JPEG", quality=90)
                (out_img / f"{stem}.jpg").write_bytes(buf.getvalue())
                (out_lab / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
                stats["images"] += 1; stats["boxes"] += len(lines)

            if not drive(perception.SURVEY_Q):
                raise RuntimeError("stopped on the way to the survey pose")
            capture("survey")
            for k, q in enumerate(extra):
                if drive(q):
                    capture(f"wide{k}")
            # close-ups over up to two parts on the table (the policy's size / identity looks)
            q0 = np.asarray(perception.SURVEY_Q, float)
            R0 = geom.gripperframe(q0)[:3, :3]
            R = ik.rot_topdown(math.atan2(R0[1, 1], R0[0, 1]))
            rng = np.random.default_rng(job["seed"])
            names = [n for n in env._parts if env.part_pose(n)[0][2] > -0.3]
            for k, name in enumerate(rng.permutation(names)[:2]):
                tgt = np.asarray(env.part_pose(name)[0][:2], float) + rng.normal(0, 0.02, 2)
                g, q = tgt.copy(), cmd.copy()
                for _ in range(3):
                    q = ik.solve([g[0], g[1], LOOK_Z], R, q)
                    if q is None:
                        break
                    hit = geom.to_plane(geom.wrist_camera(q), geom.focal("wrist"), np.array([[320.0, 180.0]]),
                                        perception.TABLE_Z)[0, :2]
                    g = g + (tgt - hit)
                if q is None or not inside(q):
                    continue
                if not drive(perception.SURVEY_Q) or not drive(q):
                    break
                capture(f"look{k}")
            stats["episodes"] += 1
        except Exception as exc:  # noqa: BLE001 - one bad episode must not stop the chunk
            stats["errors"].append(f"{job['task']} s{job['seed']}: {exc!r}"[:300])
        finally:
            if env is not None:
                try:
                    env.close()
                except Exception:  # noqa: BLE001
                    pass
    vol.commit()
    return stats


def _seeds(spec: str) -> list[int]:
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return out


@app.local_entrypoint()
def gen(seeds: str = "100-249", val_seeds: str = "1000-1029", tasks: str = "suite,public", chunk: int = 6):
    for split, spec in (("train", seeds), ("val", val_seeds)):
        jobs = se.build_jobs(tasks, _seeds(spec), REPO / "eval" / "hidden_suite")
        chunks = [jobs[i:i + chunk] for i in range(0, len(jobs), chunk)]
        print(f"[gen] {split}: {len(jobs)} episodes in {len(chunks)} containers", flush=True)
        tot = {"images": 0, "boxes": 0, "episodes": 0, "errors": [], "per_class": [0] * len(CLASSES)}
        t0 = time.time()
        for s in gen_chunk.map(chunks, kwargs={"split": split}, order_outputs=False):
            for k in ("images", "boxes", "episodes"):
                tot[k] += s[k]
            tot["errors"] += s["errors"]
            tot["per_class"] = [a + b for a, b in zip(tot["per_class"], s["per_class"])]
        print(f"[gen] {split}: {tot['episodes']} episodes, {tot['images']} images, {tot['boxes']} boxes, "
              f"{len(tot['errors'])} errors, {time.time() - t0:.0f}s", flush=True)
        print("       per class: " + ", ".join(f"{c} {n}" for c, n in zip(CLASSES, tot["per_class"])), flush=True)
        for e in tot["errors"][:8]:
            print("       error:", e, flush=True)


@app.function(image=train_image, gpu="L40S", cpu=8.0, memory=32768, timeout=4 * 60 * 60, volumes={VOL: vol})
def train_remote(epochs: int, model: str, imgsz: int, name: str, batch: int) -> dict:
    from ultralytics import YOLO
    root = Path(VOL) / "data"
    cfg = root / "parts.yaml"
    cfg.write_text(f"path: {root}\ntrain: train/images\nval: val/images\nnames:\n" +
                   "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
    m = YOLO(model)
    m.train(data=str(cfg), epochs=epochs, imgsz=imgsz, batch=batch, project=f"{VOL}/runs", name=name,
            exist_ok=True, fliplr=0.0, mosaic=1.0, close_mosaic=5, workers=8, verbose=False, plots=False)
    best = Path(VOL) / "runs" / name / "weights" / "best.pt"
    metrics = YOLO(str(best)).val(data=str(cfg), imgsz=imgsz, plots=False, verbose=False)
    per_class = {CLASSES[i]: round(float(metrics.box.maps[i]), 3) for i in range(len(CLASSES))}
    out = {"map50": round(float(metrics.box.map50), 3), "map50_95": round(float(metrics.box.map), 3),
           "per_class_map50_95": per_class, "best": str(best)}
    (Path(VOL) / "runs" / name / "summary.json").write_text(json.dumps(out, indent=1))
    vol.commit()
    return out


@app.local_entrypoint()
def train(epochs: int = 40, model: str = "yolo11s.pt", imgsz: int = 640, name: str = "parts-v1", batch: int = 32):
    print(json.dumps(train_remote.remote(epochs, model, imgsz, name, batch), indent=1))
