"""Step-2 feasibility gate: does policy/perception.py find the demo's grasped part on REAL step-0 frames?

    ~/rc-work/venv/bin/python sim_tools/real_gate.py [--roi-y-max 0.32]

For every kept episode in ~/rc-work/labels/labels.json (sim_tools/demo_labels.py), decode frame 0 of the
left/right/wrist videos, run detect_scene (nominal cameras, wrist pose from FK of the episode's first joint
state), and match the nearest detection to the demo grasp fingertip xy. Hit = within GATE_M.
Gate per skill: hit rate >= 60%. Runs with the sim spawn ROI and with y widened to --roi-y-max (real parts
reach y = +0.285). Saves every detection (for the corrector) to ~/rc-work/labels/real_detections.json and
overlays to ~/rc-work/labels/overlays/.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

WORK = Path(os.environ.get("RC_WORK") or Path.home() / "rc-work")  # datasets, labels, captures, runs, weights

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from policy import perception  # noqa: E402

GATE_M = 0.06
PASS_RATE = 0.60
TOP_K = 3
CHANCE_MAX = 0.20
VIEWS = ("left", "right", "wrist")
LABELS = WORK / "labels"


def first_frames(root: Path, episodes: list[int]) -> dict[int, dict]:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset("w3joe/reality-check-dataset", revision="v3.0", root=str(root), video_backend="pyav")
    starts = dict(zip(ds.meta.episodes["episode_index"], ds.meta.episodes["dataset_from_index"]))
    out = {}
    for e in episodes:
        item = ds[int(starts[e])]
        assert int(item["episode_index"]) == e and int(item["frame_index"]) == 0, (e, item["frame_index"])
        imgs = {v: (item[f"observation.images.{v}"].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
                for v in VIEWS}
        out[e] = {"images": imgs, "q0": item["observation.state"].numpy()[:6].astype(float)}
    return out


def run(frames: dict, labels: list[dict], roi_y_max: float) -> list[dict]:
    perception.ROI_Y = (perception.ROI_Y[0], roi_y_max)
    rows = []
    for lab in labels:
        f = frames[lab["episode"]]
        scene = perception.detect_scene(f["images"], joint_pos=f["q0"])
        g = np.array(lab["grasp"]["xyz"][:2])
        d = [float(np.linalg.norm(det.xyz_base[:2] - g)) for det in scene.parts]
        k = int(np.argmin(d)) if d else -1
        rows.append({"episode": lab["episode"], "skill": lab["skill"], "n_det": len(scene.parts),
                     "nearest_m": d[k] if d else None, "hit": bool(d and d[k] <= GATE_M), "nearest_idx": k,
                     "detections": [{"xyz": det.xyz_base.round(4).tolist(), "size_m": round(det.size_m, 4),
                                     "elongation": round(det.elongation, 3), "yaw": round(float(getattr(det, "yaw", 0.0)), 4),
                                     "views": det.views, "score": round(det.score, 2)} for det in scene.parts],
                     "_scene": scene})
    return rows


def _top_hit(dets: list[dict], g: np.ndarray, k: int = TOP_K) -> bool:
    top = sorted(dets, key=lambda d: -d["score"])[:k]
    return any(np.linalg.norm(np.array(d["xyz"][:2]) - g) <= GATE_M for d in top)


def report(rows: list[dict], labels: list[dict], tag: str) -> dict[str, bool]:
    """Gate per skill: part in the top-TOP_K detections by score in >= PASS_RATE of episodes, AND the same
    measure against OTHER episodes' grasp points (>= 12 cm from this one's: chance) <= CHANCE_MAX."""
    grasp = {lab["episode"]: np.array(lab["grasp"]["xyz"][:2]) for lab in labels}
    print(f"\n=== {tag}: gate = part in top-{TOP_K} by score (within {GATE_M * 100:.0f} cm) >= "
          f"{100 * PASS_RATE:.0f}% and chance <= {100 * CHANCE_MAX:.0f}%")
    verdict = {}
    for skill in ("tray", "nut", "bolt_hole"):
        R = [r for r in rows if r["skill"] == skill]
        if not R:
            continue
        top = np.mean([_top_hit(r["detections"], grasp[r["episode"]]) for r in R])
        chance = np.mean([_top_hit(r["detections"], grasp[o["episode"]]) for r in R for o in R
                          if np.linalg.norm(grasp[o["episode"]] - grasp[r["episode"]]) >= 0.12] or [0.0])
        anyhit = np.mean([r["hit"] for r in R])
        verdict[skill] = bool(top >= PASS_RATE and chance <= CHANCE_MAX)
        print(f"  {skill:9s} n={len(R):2d}  top-{TOP_K} {100 * top:5.1f}%  chance {100 * chance:5.1f}%  -> "
              f"{'PASS' if verdict[skill] else 'FAIL'}   (any-det {100 * anyhit:.0f}%, detections/ep median "
              f"{int(np.median([r['n_det'] for r in R]))})")
        miss = [r["episode"] for r in R if not _top_hit(r["detections"], grasp[r["episode"]])]
        if miss:
            print(f"            top-{TOP_K} misses: {miss}")
    return verdict


def overlays(frames: dict, labels: list[dict], rows: list[dict], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    by_ep = {lab["episode"]: lab for lab in labels}
    for r in rows:
        lab, scene = by_ep[r["episode"]], r["_scene"]
        g = np.array(lab["grasp"]["xyz"])
        tiles = []
        for v in ("left", "right", "wrist"):
            img = cv2.cvtColor(frames[r["episode"]]["images"][v], cv2.COLOR_RGB2BGR)
            cam = scene.cams.get(v)
            if cam is not None:
                for i, det in enumerate(scene.parts):
                    p = cam.project(det.xyz_base)
                    if p is not None:
                        col = (0, 255, 0) if i == r["nearest_idx"] and r["hit"] else (0, 165, 255)
                        cv2.circle(img, (int(p[0]), int(p[1])), 7, col, 2)
                p = cam.project(np.array([g[0], g[1], perception.TABLE_Z]))
                if p is not None:
                    cv2.drawMarker(img, (int(p[0]), int(p[1])), (255, 0, 255), cv2.MARKER_CROSS, 18, 2)
            cv2.putText(img, f"ep{r['episode']} {r['skill']} {v} {'HIT' if r['hit'] else 'MISS'}", (8, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            tiles.append(img)
        cv2.imwrite(str(out / f"ep{r['episode']:03d}_{'hit' if r['hit'] else 'miss'}.jpg"), np.hstack(tiles))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(WORK / "datasets" / "reality-check-dataset"))
    ap.add_argument("--roi-y-max", type=float, default=0.32)
    ap.add_argument("--split", choices=("tune", "holdout", "all"), default="all",
                    help="tune = even episode_index, holdout = odd (tune perception on even only)")
    args = ap.parse_args()
    labels = [x for x in json.loads((LABELS / "labels.json").read_text())["labels"] if "grasp" in x]
    if args.split != "all":
        labels = [x for x in labels if x["episode"] % 2 == (0 if args.split == "tune" else 1)]
    frames = first_frames(Path(args.root), [x["episode"] for x in labels])
    rows = run(frames, labels, args.roi_y_max)
    verdict = report(rows, labels, f"split={args.split}, ROI y <= {args.roi_y_max}")
    overlays(frames, labels, rows, LABELS / "overlays")
    (LABELS / "real_detections.json").write_text(json.dumps(
        {"roi_y_max": args.roi_y_max, "gate_m": GATE_M,
         "rows": [{k: v for k, v in r.items() if k != "_scene"} for r in rows]}, indent=1))
    print(f"\ngate verdict (widened ROI): {verdict}\noverlays -> {LABELS / 'overlays'}")


if __name__ == "__main__":
    main()
