"""Fit grasp and ranking models from real demo labels and real detections only."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

WORK = Path(os.environ.get("RC_WORK") or Path.home() / "rc-work")  # datasets, labels, captures, runs, weights

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from policy.corrector import grasp_features, identity_height, rank_features  # noqa: E402
from policy.kinematics import TABLE_Z  # noqa: E402

LAMBDAS = (0.01, 0.1, 1.0, 10.0, 100.0)


def detection(row):
    return SimpleNamespace(xyz_base=np.array(row["xyz"], float), score=row["score"],
                           size_m=row["size_m"], elongation=row["elongation"],
                           yaw=row["yaw"], views=row["views"])


def scale_fit(x):
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-8] = 1.0
    return center, scale


def ridge_fit(x, y, lam):
    center, scale = scale_fit(x)
    z = (x - center) / scale
    intercept = y.mean(axis=0)
    coef = np.linalg.solve(z.T @ z + lam * np.eye(z.shape[1]), z.T @ (y - intercept))
    return {"kind": "ridge", "center": center.tolist(), "scale": scale.tolist(),
            "intercept": intercept.tolist(), "coef": coef.tolist()}


def predict(model, x):
    if model["kind"] == "mean":
        return np.asarray(model["value"])
    return (np.asarray(model["intercept"]) +
            ((x - np.asarray(model["center"])) / np.asarray(model["scale"])) @
            np.asarray(model["coef"]))


def angle_error(a, b):
    return np.abs((a - b + math.pi / 2) % math.pi - math.pi / 2)


def error(pred, truth, target):
    if target == "yaw":
        return angle_error(np.arctan2(pred[..., 0], pred[..., 1]) / 2,
                           np.arctan2(truth[..., 0], truth[..., 1]) / 2)
    return np.abs(pred - truth)


def regress_loo(x, y, baseline, target, mean_only=False):
    n = len(x)
    mean = np.empty_like(y)
    ridge = {lam: np.empty_like(y) for lam in LAMBDAS}
    for i in range(n):
        mask = np.arange(n) != i
        mean[i] = y[mask].mean(axis=0)
        if not mean_only:
            for lam in LAMBDAS:
                ridge[lam][i] = predict(ridge_fit(x[mask], y[mask], lam), x[i])
    if mean_only:
        return {"kind": "mean", "value": y.mean(axis=0).tolist()}, {
            "identity": baseline, "mean": mean, "ridge": mean}, None
    lam = min(LAMBDAS, key=lambda v: float(np.mean(error(ridge[v], y, target))))
    predictions = {"identity": baseline, "mean": mean, "ridge": ridge[lam]}
    best = min(predictions, key=lambda k: float(np.mean(error(predictions[k], y, target))))
    if best == "identity":
        model = {"kind": "identity"}
    elif best == "mean":
        model = {"kind": "mean", "value": y.mean(axis=0).tolist()}
    else:
        model = ridge_fit(x, y, lam)
        model["lambda"] = lam
    return model, predictions, lam


def fit_ranker(episodes):
    xs, ys, ws = [], [], []
    for e in episodes:
        if e["match"] is None:
            continue
        n = len(e["dets"])
        for i, d in enumerate(e["dets"]):
            xs.append(rank_features(d))
            ys.append(float(i == e["match"]))
            ws.append(1.0 if i == e["match"] else 1.0 / max(1, n - 1))
    x, y, w = np.asarray(xs), np.asarray(ys), np.asarray(ws)
    center, scale = scale_fit(x)
    z = np.column_stack([np.ones(len(x)), (x - center) / scale])
    beta = np.zeros(z.shape[1])
    reg = np.diag([1e-6] + [1.0] * (z.shape[1] - 1))
    for _ in range(40):
        p = 1 / (1 + np.exp(-np.clip(z @ beta, -30, 30)))
        grad = z.T @ (w * (p - y)) + reg @ beta
        h = z.T @ ((w * p * (1 - p))[:, None] * z) + reg
        step = np.linalg.solve(h, grad)
        beta -= step
        if np.linalg.norm(step) < 1e-7:
            break
    return {"center": center.tolist(), "scale": scale.tolist(),
            "intercept": float(beta[0]), "coef": beta[1:].tolist()}


def rank_hits(e, model):
    if not e["dets"]:
        return False
    if model is None:
        chosen = max(e["dets"], key=lambda d: d.score)
    else:
        center, scale, coef = map(np.asarray, (model["center"], model["scale"], model["coef"]))
        chosen = max(e["dets"], key=lambda d: ((rank_features(d) - center) / scale) @ coef)
    return np.linalg.norm(chosen.xyz_base[:2] - e["label"]["grasp"]["xyz"][:2]) <= 0.06


def print_errors(skill, rows, preds, ys, rank_base, rank_model, subset):
    idx = np.array([i for i, e in enumerate(rows) if subset(e)])
    all_episodes = [e for e in rank_base if subset(e)]
    if len(idx) == 0:
        return
    bits = []
    methods = ("identity", "mean") if skill == "bolt_hole" else ("identity", "mean", "ridge")
    for method in methods:
        dx = preds["dx"][method][idx] - ys["dx"][idx]
        dy = preds["dy"][method][idx] - ys["dy"][idx]
        xy = np.hypot(dx, dy) * 1000
        yaw = np.degrees(error(preds["yaw"][method][idx], ys["yaw"][idx], "yaw"))
        h = error(preds["height"][method][idx], ys["height"][idx], "height") * 1000
        bits.append(f"{method}:xy={np.median(xy):.1f}/{np.percentile(xy,90):.1f}mm "
                    f"yaw={np.median(yaw):.1f}deg height={np.median(h):.1f}mm")
    baseline = np.mean([e["base_hit"] for e in all_episodes])
    learned = np.mean([e["rank_hit"] for e in all_episodes])
    print(f"  {skill}: matched n={len(idx)}, rank n={len(all_episodes)} "
          f"baseline={baseline:.1%} LOO={learned:.1%}")
    for b in bits:
        print("    " + b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, default=WORK / "labels/labels.json")
    ap.add_argument("--detections", type=Path, default=WORK / "labels/real_detections.json")
    ap.add_argument("--output", type=Path, default=WORK / "weights-ik/ik/corrector.json")
    args = ap.parse_args()
    labels = json.loads(args.labels.read_text())["labels"]
    det_rows = json.loads(args.detections.read_text())["rows"]
    by_episode = {r["episode"]: r for r in det_rows}
    if len(by_episode) != len(det_rows) or set(by_episode) != {l["episode"] for l in labels}:
        raise ValueError("detections must contain exactly one row for every real label")
    skills = {}
    for skill in ("tray", "nut", "bolt_hole"):
        episodes = []
        for lab in labels:
            if lab["skill"] != skill:
                continue
            dets = [detection(d) for d in by_episode[lab["episode"]]["detections"]]
            distances = [np.linalg.norm(d.xyz_base[:2] - lab["grasp"]["xyz"][:2]) for d in dets]
            m = int(np.argmin(distances)) if distances and min(distances) <= 0.06 else None
            episodes.append({"label": lab, "dets": dets, "match": m})
        rows = [e for e in episodes if e["match"] is not None]
        print(f"\n{skill}: {len(episodes)} episodes, {len(rows)} matched, "
              f"{len(episodes)-len(rows)} excluded from detection regressions")
        x = np.array([grasp_features(e["dets"][e["match"]]) for e in rows])
        dets = [e["dets"][e["match"]] for e in rows]
        labs = [e["label"] for e in rows]
        ys = {
            "dx": np.array([l["grasp"]["xyz"][0] - d.xyz_base[0] for l,d in zip(labs,dets)]),
            "dy": np.array([l["grasp"]["xyz"][1] - d.xyz_base[1] for l,d in zip(labs,dets)]),
            "height": np.array([l["grasp"]["xyz"][2] - TABLE_Z for l in labs]),
            "yaw": np.array([[math.sin(2*l["grasp"]["yaw"]), math.cos(2*l["grasp"]["yaw"])] for l in labs]),
        }
        identity = {"dx": np.zeros(len(rows)), "dy": np.zeros(len(rows)),
                    "height": np.array([identity_height(d) for d in dets]),
                    "yaw": np.array([[math.sin(2*d.yaw), math.cos(2*d.yaw)] for d in dets])}
        models, preds = {}, {}
        for name in ys:
            models[name], preds[name], lam = regress_loo(
                x, ys[name], identity[name], name, mean_only=(skill == "bolt_hole"))
            print(f"  {name}: chosen={models[name]['kind']}, best ridge lambda={lam}")
        if skill == "bolt_hole":
            all_labs = [e["label"] for e in episodes]
            for name, vals in {
                "height": [l["grasp"]["xyz"][2] - TABLE_Z for l in all_labs],
                "yaw": [[math.sin(2*l["grasp"]["yaw"]), math.cos(2*l["grasp"]["yaw"])] for l in all_labs],
            }.items():
                models[name] = {"kind": "mean", "value": np.mean(vals, axis=0).tolist()}
                for i, e in enumerate(rows):
                    others = [v for lab, v in zip(all_labs, vals)
                              if lab["episode"] != e["label"]["episode"]]
                    preds[name]["mean"][i] = np.mean(others, axis=0)
        for e in episodes:
            e["base_hit"] = rank_hits(e, None)
            training = [o for o in episodes if o is not e]
            model = fit_ranker(training) if skill != "bolt_hole" else None
            e["rank_hit"] = rank_hits(e, model)
        base = np.mean([e["base_hit"] for e in episodes])
        learned = np.mean([e["rank_hit"] for e in episodes])
        ranker = fit_ranker(episodes) if skill != "bolt_hole" and learned > base else None
        print(f"  ranker shipped={ranker is not None}")
        print_errors(skill, rows, preds, ys, episodes, ranker, lambda e: True)
        print("  odd episodes:")
        print_errors(skill, rows, preds, ys, episodes, ranker, lambda e: e["label"]["episode"] % 2 == 1)
        def median(key):
            return float(np.median([e["label"][key] for e in episodes if key in e["label"]]))
        def tilt_heading(key):
            angles = []
            for e in episodes:
                pose = e["label"][key]
                if pose["tilt_deg"] < 5:
                    continue
                delta = np.asarray(pose["xyz"]) - np.asarray(pose["site_xyz"])
                angles.append(math.atan2(delta[1], delta[0]) - pose["yaw"])
            if not angles:
                return 0.0
            angles = np.asarray(angles)
            if abs(np.mean(np.exp(1j * angles))) < 0.3:
                return 0.0
            distances = np.abs((angles[:, None] - angles[None, :] + math.pi) %
                               (2 * math.pi) - math.pi)
            return float(math.degrees((angles[np.argmin(distances.sum(axis=1))] +
                                       math.pi) % (2 * math.pi) - math.pi))
        prior = {"release_xy": np.median([e["label"]["release_offset_xy"] for e in episodes
                                           if "release_offset_xy" in e["label"]], axis=0).tolist(),
                 "release_height": median("release_height_above_seat"),
                 "grasp_tilt_deg": float(np.median([e["label"]["grasp"]["tilt_deg"] for e in episodes])),
                 "release_tilt_deg": float(np.median([e["label"]["release"]["tilt_deg"] for e in episodes])),
                 "grasp_tilt_heading_deg": tilt_heading("grasp"),
                 "release_tilt_heading_deg": tilt_heading("release"),
                 "approach_height": float(np.median([e["label"]["approach_z"] - e["label"]["grasp"]["xyz"][2]
                                                      for e in episodes])),
                 "grasp_opening": median("grasp_opening")}
        skills[skill] = {"ranker": ranker, "grasp": models, "prior": prior}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"version": 1, "skills": skills}, indent=2, allow_nan=False))
    print(f"\nSaved {args.output} ({args.output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
