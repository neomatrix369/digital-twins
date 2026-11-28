"""Evaluate policy/perception.detect_scene against the captures' ground truth.

    MUJOCO_GL not needed: reads saved PNGs + meta.json only.
    python3 sim_tools/eval_perception.py [--caps ~/rc-work/captures] [--views left,right,wrist]
        [--calibrate|--no-calibrate]

Greedy matching to GT parts in base xy (gate 5 cm). Reports recall, false positives,
median/p90 XY error, whether the instruction's target part was found, the fitted fixture
pose error (xy cm / yaw deg) vs GT, the instruction-target SEAT xy error (seat_targets vs
the capture's GT seat positions), and detect_scene timing. Metrics print separately for
seeds 0-7 (the tuning set) and 8-15 (held out). Overlays go to <caps>/overlays/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

WORK = Path(os.environ.get("RC_WORK") or Path.home() / "rc-work")  # datasets, labels, captures, runs, weights

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from policy.perception import (Detection, Scene, detect_scene, nominal_cameras,  # noqa: E402
                               seat_targets)

GATE = 0.05
TUNED_SEEDS = range(0, 8)
HELDOUT_SEEDS = range(8, 16)


# instruction word -> which GT part (by shape/size). Returns a predicate on part dicts.
def target_pred(instruction: str, parts: list[dict]):
    text = instruction.lower()
    def is_target(p):
        if "washer" in text:
            return p["shape"] == "washer"
        if "nut" in text and "bolt" not in text:
            return p["shape"] == "nut"
        if "bolt" in text:
            bolts = [q for q in parts if q["shape"] == "bolt"]
            if p["shape"] != "bolt":
                return False
            if "smaller" in text or "shorter" in text:
                return p["length"] == min(b["length"] for b in bolts)
            if "larger" in text:
                return p["length"] == max(b["length"] for b in bolts)
            return True
        return False
    return is_target


def match(dets: list[Detection], parts: list[dict]):
    """Greedy 5cm-xy matching. Returns (matches {part idx -> (det idx, dist)}, fp, misses)."""
    cands = []
    for di, d in enumerate(dets):
        for pi, p in enumerate(parts):
            cands.append((np.hypot(*(d.xyz_base[:2] - np.array(p["pos_base"][:2]))), di, pi))
    cands.sort()
    used_d, used_p, matches = set(), set(), {}
    for dist, di, pi in cands:
        if dist > GATE or di in used_d or pi in used_p:
            continue
        matches[pi] = (di, dist)
        used_d.add(di)
        used_p.add(pi)
    fps = [i for i in range(len(dets)) if i not in used_d]
    misses = [i for i in range(len(parts)) if i not in matches]
    return matches, fps, misses


def draw_overlay(ep_dir: Path, meta: dict, dets: list[Detection], matches: dict,
                 cams: dict, out_dir: Path, tag: str) -> None:
    for view in ("left", "right"):
        img = cv2.imread(str(ep_dir / f"obs_{view}.png"))
        if img is None:
            continue
        cam = cams[view]
        for pi, p in enumerate(meta["parts"]):  # GT circles (green)
            uv = cam.project(np.array(p["pos_base"]))
            if uv is not None and 0 <= uv[0] < 640 and 0 <= uv[1] < 360:
                cv2.circle(img, tuple(np.round(uv).astype(int)), 8,
                           (0, 255, 0) if pi in matches else (0, 0, 255), 2)
        for d in dets:  # detections (cyan cross)
            uv = cam.project(d.xyz_base)
            if uv is not None and 0 <= uv[0] < 640 and 0 <= uv[1] < 360:
                cv2.drawMarker(img, tuple(np.round(uv).astype(int)), (255, 255, 0),
                               cv2.MARKER_CROSS, 14, 2)
        out_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / f"{tag}_{ep_dir.parent.name}_{ep_dir.name}_{view}.png"), img)


def target_seat_err(meta: dict, scene: Scene, tgt: list[int]) -> float | None:
    """XY error of the placement target: seat_targets() vs the capture's GT seat xy."""
    if not tgt or "seats" not in meta:
        return None
    tgt_names = {meta["parts"][pi]["name"] for pi in tgt}
    seat_ids = {g["seat"] for g in meta["goals"] if g["seat"] and g["part"] in tgt_names}
    pred = seat_targets(scene)
    errs = []
    for sid in seat_ids:
        if sid in pred and sid in meta["seats"]:
            errs.append(float(np.linalg.norm(pred[sid][:2] - np.array(meta["seats"][sid]["xy"]))))
    return min(errs) if errs else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--caps", default=str(WORK / "captures"))
    ap.add_argument("--views", default="left,right")
    ap.add_argument("--calibrate", action=argparse.BooleanOptionalAction, default=True)
    args = ap.parse_args()
    caps = Path(args.caps)
    views = args.views.split(",")
    cams = nominal_cameras(wrist="wrist" in views)
    tag = f"{'_'.join(views)}{'_cal' if args.calibrate else '_nocal'}"

    recs = []  # per-episode dict
    for meta_path in sorted(caps.glob("*/*/meta.json")):
        meta = json.loads(meta_path.read_text())
        ep_dir = meta_path.parent
        images = {v: cv2.cvtColor(cv2.imread(str(ep_dir / f"obs_{v}.png")), cv2.COLOR_BGR2RGB)
                  for v in views}
        t0 = time.perf_counter()
        scene = detect_scene(images, cams, calibrate=args.calibrate)
        ms = 1000 * (time.perf_counter() - t0)
        parts = meta["parts"]
        matches, fps, misses = match(scene.parts, parts)
        pred = target_pred(meta["instruction"], parts)
        tgt = [pi for pi, p in enumerate(parts) if pred(p)]
        found = all(pi in matches for pi in tgt) if tgt else True
        # fixture pose error vs GT
        f_err_xy = float(np.linalg.norm(scene.fixture_xy -
                                        np.array([meta["fixture"]["x"], meta["fixture"]["y"]])))
        f_err_yaw = abs((scene.fixture_yaw - meta["fixture"]["yaw"] + np.pi) % (2 * np.pi) - np.pi)
        seat_err = target_seat_err(meta, scene, tgt)
        recs.append({"id": f"{meta['task_id'][:14]}/s{meta['seed']}", "seed": meta["seed"],
                     "parts": len(parts), "dets": len(scene.parts), "match": len(matches),
                     "fp": len(fps), "miss": len(misses),
                     "err": [d for _, d in matches.values()], "found": found,
                     "fxy": f_err_xy, "fyaw": np.degrees(f_err_yaw), "seat": seat_err,
                     "ms": ms})
        draw_overlay(ep_dir, meta, scene.parts, matches, cams, caps / "overlays", tag)

    def report(title: str, sel: list[dict]) -> None:
        if not sel:
            return
        errs = [e for r in sel for e in r["err"]]
        seats = [r["seat"] for r in sel if r["seat"] is not None]
        print(f"\n== {title} ({len(sel)} episodes) ==")
        print(f"{'episode':22} {'pts':>3} {'dets':>4} {'mch':>3} {'fp':>3} {'miss':>4} "
              f"{'err':>8} {'tgt':>4} {'fixErr':>12} {'seatErr':>8} {'ms':>6}")
        for r in sel:
            print(f"{r['id']:22} {r['parts']:3} {r['dets']:4} {r['match']:3} {r['fp']:3} "
                  f"{r['miss']:4} {f'{1000*np.median(r['err']):.1f}mm' if r['err'] else '-':>8} "
                  f"{str(r['found']):>4} {100*r['fxy']:5.1f}cm/{r['fyaw']:4.1f}d "
                  f"{f'{100*r['seat']:.1f}cm' if r['seat'] is not None else '-':>8} {r['ms']:6.0f}")
        print(f"  recall {sum(r['match'] for r in sel)}/{sum(r['parts'] for r in sel)} parts, "
              f"{sum(r['fp'] for r in sel)} FPs, target found {sum(r['found'] for r in sel)}/{len(sel)}")
        if errs:
            print(f"  part XY err: median {1000*np.median(errs):.1f}mm "
                  f"p90 {1000*np.percentile(errs, 90):.1f}mm max {1000*max(errs):.1f}mm")
        fx = [r["fxy"] for r in sel]
        fy = [r["fyaw"] for r in sel]
        print(f"  fixture err: xy median {100*np.median(fx):.1f}cm p90 {100*np.percentile(fx,90):.1f}cm "
              f"max {100*max(fx):.1f}cm | yaw median {np.median(fy):.1f}d "
              f"p90 {np.percentile(fy,90):.1f}d max {max(fy):.1f}d")
        if seats:
            print(f"  target-seat XY err: median {100*np.median(seats):.1f}cm "
                  f"p90 {100*np.percentile(seats,90):.1f}cm max {100*max(seats):.1f}cm")
        ms = [r["ms"] for r in sel]
        print(f"  detect_scene: median {np.median(ms):.0f}ms max {max(ms):.0f}ms (single thread)")

    print(f"config: views={views} calibrate={args.calibrate}")
    report("seeds 0-7 (tuned)", [r for r in recs if r["seed"] in TUNED_SEEDS])
    report("seeds 8-15 (held out)", [r for r in recs if r["seed"] in HELDOUT_SEEDS])
    report("all", recs)


if __name__ == "__main__":
    main()
