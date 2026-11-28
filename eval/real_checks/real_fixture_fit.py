"""Real-data check of the scripted policy's fixture fit (perception.fit_fixture) on the organisers' REAL demos.

For every kept real episode with a release label (~/rc-work/labels/labels.json, made by
salvina/ik-perception's sim_tools/demo_labels.py from FK of the real joints): fit the fixture on frame 0's
wrist image at the episode's real start joints, put the released seat (tray / hex_m30 / bore_m16) at the
fitted pose, and measure its xy distance to where the human actually released the part. Baseline: the same
seat at the nominal fixture pose (the fit's starting guess). Releases sit ~1.2-1.5 cm from the true seat
centre on their own, so a working fit lands near that, a failed one far off. Writes nothing.

    ~/rc-work/venv/bin/python eval/real_checks/real_fixture_fit.py [--episodes 0-89] [--save-overlays DIR]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from policy.scripted import geom, perception  # noqa: E402

WORK = Path(os.environ.get("RC_WORK") or Path.home() / "rc-work")
SEAT = {"tray": "tray", "nut": "hex_m30", "bolt_hole": "bore_m16"}
NOMINAL = (0.594, 0.009, -math.pi / 2)


def seat_xy(pose, seat: str) -> np.ndarray:
    x, y, yaw = pose
    lx, ly = geom.G()["seats_in_fixture_frame"][seat]["local_xy"]
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([x + c * lx - s * ly, y + s * lx + c * ly])


def first_frames(episodes: list[int]) -> dict[int, dict]:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    ds = LeRobotDataset("w3joe/reality-check-dataset", revision="v3.0",
                        root=str(WORK / "datasets" / "reality-check-dataset"), video_backend="pyav")
    starts = dict(zip(ds.meta.episodes["episode_index"], ds.meta.episodes["dataset_from_index"]))
    out = {}
    for e in episodes:
        it = ds[int(starts[e])]
        out[e] = {"wrist": (it["observation.images.wrist"].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8),
                  "q0": it["observation.state"].numpy()[:6].astype(float)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--save-overlays", default="")
    args = ap.parse_args()
    labels = [l for l in json.loads((WORK / "labels" / "labels.json").read_text())["labels"]
              if "release" in l and l.get("skill") in SEAT]
    frames = first_frames([l["episode"] for l in labels])
    rows = []
    for l in labels:
        f = frames[l["episode"]]
        t0 = time.time()
        pose, score = perception.fit_fixture(f["wrist"], f["q0"])
        cyan = float(perception.cyan_mask(f["wrist"]).mean())
        rel = np.array(l["release"]["xyz"][:2])
        seat = SEAT[l["skill"]]
        rows.append({"ep": l["episode"], "skill": l["skill"], "score": score, "cyan_frac": cyan,
                     "pose": pose, "fit_err": float(np.linalg.norm(seat_xy(pose, seat) - rel)),
                     "nom_err": float(np.linalg.norm(seat_xy(NOMINAL, seat) - rel)), "s": time.time() - t0})
        r = rows[-1]
        print(f"ep{r['ep']:3} {r['skill']:9} fit ({pose[0]:.3f},{pose[1]:.3f},{math.degrees(pose[2]):6.1f}d) "
              f"iou {score:.2f} cyan {100*cyan:4.1f}%  seat-vs-release: fitted {100*r['fit_err']:5.1f}cm  "
              f"nominal {100*r['nom_err']:5.1f}cm  ({r['s']:.1f}s)", flush=True)
        if args.save_overlays:
            import cv2
            out = Path(args.save_overlays); out.mkdir(parents=True, exist_ok=True)
            img = cv2.cvtColor(f["wrist"], cv2.COLOR_RGB2BGR)
            m = perception.cyan_mask(f["wrist"]).astype(bool)
            img[m] = (0.5 * img[m] + [0, 128, 128]).astype(np.uint8)
            cv2.imwrite(str(out / f"ep{r['ep']:03d}.jpg"), img)
    print()
    for sk in SEAT:
        R = [r for r in rows if r["skill"] == sk]
        if not R:
            continue
        fe, ne = np.array([r["fit_err"] for r in R]), np.array([r["nom_err"] for r in R])
        print(f"{sk:9} n={len(R):2}  seat-vs-release median: fitted {100*np.median(fe):.1f}cm (p90 {100*np.percentile(fe,90):.1f}) "
              f"| nominal {100*np.median(ne):.1f}cm (p90 {100*np.percentile(ne,90):.1f}) | fitted better in "
              f"{int((fe < ne).sum())}/{len(R)} | median IoU {np.median([r['score'] for r in R]):.2f}")
    P = np.array([r["pose"] for r in rows])
    print(f"fitted pose spread over episodes: x {100*P[:,0].std():.1f}cm  y {100*P[:,1].std():.1f}cm  "
          f"yaw {math.degrees(P[:,2].std()):.1f}deg  (the real fixture barely moves between demos)")


if __name__ == "__main__":
    main()
