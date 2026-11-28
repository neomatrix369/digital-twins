"""A/B of the fixture colour mask used by perception.fit_fixture, on SIM (true pose) and REAL (release points).

    ~/rc-work/venv/bin/python eval/real_checks/fixture_mask_ab.py

SIM: the 32 public-task captures (~/rc-work/captures/*/seed*/obs_wrist.png at the home pose, meta.json holds the
true fixture pose): fitted pose error. REAL: frame 0 of every labelled real demo (cached as
~/rc-work/real-wrist-raw/frames.npz on first use): seat-vs-release distance as in real_fixture_fit.py.
Masks: `current` (perception.cyan_mask) and `pale` (same hue band, saturation floor for the real cell's pale
print). Writes nothing in the repo.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(Path(__file__).parent))
from policy.scripted import perception  # noqa: E402
from real_fixture_fit import SEAT, WORK, first_frames, seat_xy  # noqa: E402

CURRENT = perception.cyan_mask


def pale_mask(rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return ((h >= 85) & (h <= 110) & (s >= 20) & (v >= 110)).astype(np.uint8)


MASKS = {"current": CURRENT, "pale": pale_mask}


def real_frames() -> tuple[list[dict], dict]:
    labels = [l for l in json.loads((WORK / "labels" / "labels.json").read_text())["labels"]
              if "release" in l and l.get("skill") in SEAT]
    cache = WORK / "real-wrist-raw" / "frames.npz"
    if cache.exists():
        z = np.load(cache)
        fr = {int(e): {"wrist": z[f"w{e}"], "q0": z[f"q{e}"]} for e in z["eps"]}
    else:
        fr = first_frames([l["episode"] for l in labels])
        cache.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cache, eps=np.array(list(fr)), **{f"w{e}": f["wrist"] for e, f in fr.items()},
                            **{f"q{e}": f["q0"] for e, f in fr.items()})
    return labels, fr


def main() -> None:
    from policy.scripted import geom
    home = np.array(geom.G()["home_q"], float)
    sims = []
    for mp in sorted((WORK / "captures").glob("*/seed*/meta.json")):
        m = json.loads(mp.read_text())
        img = cv2.cvtColor(cv2.imread(str(mp.parent / "obs_wrist.png")), cv2.COLOR_BGR2RGB)
        sims.append((img, (m["fixture"]["x"], m["fixture"]["y"], m["fixture"]["yaw"])))
    labels, fr = real_frames()
    for name, fn in MASKS.items():
        perception.cyan_mask = fn
        se, sy = [], []
        for img, gt in sims:
            p, _ = perception.fit_fixture(img, home)
            se.append(math.hypot(p[0] - gt[0], p[1] - gt[1]))
            sy.append(abs(math.degrees((p[2] - gt[2] + math.pi) % (2 * math.pi) - math.pi)))
        res = {}
        for l in labels:
            f = fr[l["episode"]]
            p, _ = perception.fit_fixture(f["wrist"], f["q0"])
            res.setdefault(l["skill"], []).append(np.linalg.norm(seat_xy(p, SEAT[l["skill"]]) - np.array(l["release"]["xyz"][:2])))
        print(f"[{name:7}] SIM fixture err: xy median {1000*np.median(se):.1f}mm p90 {1000*np.percentile(se,90):.1f}mm "
              f"max {1000*max(se):.1f}mm | yaw median {np.median(sy):.2f}deg max {max(sy):.2f}deg (n={len(se)})")
        print(f"[{name:7}] REAL seat-vs-release median: " + ", ".join(
            f"{k} {100*np.median(v):.1f}cm (p90 {100*np.percentile(v,90):.1f})" for k, v in res.items()), flush=True)
    perception.cyan_mask = CURRENT


if __name__ == "__main__":
    main()
