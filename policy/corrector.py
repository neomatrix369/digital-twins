"""Real-demo grasp and placement priors, with a no-weights fallback."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from .kinematics import TABLE_Z


def rank_features(det):
    return np.array([math.log1p(max(0.0, det.score)), det.size_m, det.elongation,
                     len(det.views), float("wrist" in det.views), *det.xyz_base[:2]], float)


def grasp_features(det):
    return np.array([*det.xyz_base, det.size_m, det.elongation,
                     math.sin(2 * det.yaw), math.cos(2 * det.yaw), len(det.views) / 3], float)


def identity_height(det):
    if det.elongation > 1.8:
        return max(0.5 * det.size_m / det.elongation, 0.008)
    return 0.002 if det.size_m > 0.045 else 0.045


def _predict(model, x, default):
    kind = model.get("kind", "identity")
    if kind == "identity":
        return np.asarray(default, float)
    if kind == "mean":
        return np.asarray(model["value"], float)
    if kind == "ridge":
        z = (x - np.asarray(model["center"])) / np.asarray(model["scale"])
        return np.asarray(model["intercept"]) + z @ np.asarray(model["coef"])
    raise ValueError("unknown model")


class Corrector:
    def __init__(self, skills=None):
        self.skills = skills or {}

    def rank(self, skill, dets):
        if not dets:
            return None
        model = self.skills.get(skill, {}).get("ranker")
        if model is None:
            return max(dets, key=lambda d: d.score)
        center, scale = np.asarray(model["center"]), np.asarray(model["scale"])
        coef = np.asarray(model["coef"])
        return max(dets, key=lambda d: float(((rank_features(d) - center) / scale) @ coef))

    def grasp(self, skill, det):
        models = self.skills.get(skill, {}).get("grasp", {})
        x = grasp_features(det)
        dx = float(_predict(models.get("dx", {}), x, 0))
        dy = float(_predict(models.get("dy", {}), x, 0))
        height = float(_predict(models.get("height", {}), x, identity_height(det)))
        yaw_vec = _predict(models.get("yaw", {}), x,
                           [math.sin(2 * det.yaw), math.cos(2 * det.yaw)])
        yaw = 0.5 * math.atan2(float(yaw_vec[0]), float(yaw_vec[1]))
        return np.asarray(det.xyz_base[:2], float) + [dx, dy], yaw, TABLE_Z + height

    def place(self, skill, seat_xyz):
        prior = self.skills.get(skill, {}).get("prior", {})
        xyz = np.asarray(seat_xyz, float).copy()
        xyz[:2] += prior.get("release_xy", [0.0, 0.0])
        xyz[2] += prior.get("release_height", 0.0)
        return xyz, float(prior.get("release_tilt_deg", 0.0))

    def prior(self, skill, name):
        return self.skills.get(skill, {}).get("prior", {}).get(name)


def load_corrector(weights_dir):
    try:
        path = Path(weights_dir)
        if path.is_dir():
            path = path / "ik" / "corrector.json"
        data = json.loads(path.read_text())
        if data["version"] != 1 or not isinstance(data["skills"], dict):
            raise ValueError("invalid corrector schema")
        for skill in data["skills"].values():
            if not isinstance(skill, dict):
                raise ValueError("invalid skill")
            prior = skill.get("prior", {})
            if not isinstance(prior, dict):
                raise ValueError("invalid priors")
            if "release_xy" in prior:
                offset = np.asarray(prior["release_xy"], float)
                if offset.shape != (2,) or not np.isfinite(offset).all():
                    raise ValueError("invalid release offset")
            for key in ("release_height", "grasp_tilt_deg", "release_tilt_deg",
                        "grasp_tilt_heading_deg", "release_tilt_heading_deg",
                        "approach_height", "grasp_opening"):
                if key in prior:
                    value = np.asarray(prior[key], float)
                    if value.shape != () or not np.isfinite(value):
                        raise ValueError("invalid prior")
            model = skill.get("ranker")
            if model is not None:
                if any(np.asarray(model[k]).shape != (7,) for k in ("center", "scale", "coef")):
                    raise ValueError("invalid ranker")
                if (any(not np.all(np.isfinite(np.asarray(model[k], float)))
                        for k in ("center", "scale", "coef")) or
                        np.any(np.asarray(model["scale"], float) <= 0)):
                    raise ValueError("invalid scale")
            for name, model in skill.get("grasp", {}).items():
                if name not in ("dx", "dy", "height", "yaw"):
                    raise ValueError("invalid grasp target")
                kind = model["kind"]
                if kind not in ("identity", "mean", "ridge"):
                    raise ValueError("invalid grasp model")
                width = 2 if name == "yaw" else 1
                shape = (2,) if name == "yaw" else ()
                if kind == "mean" and np.asarray(model["value"], float).shape != shape:
                    raise ValueError("invalid mean")
                if kind == "mean" and not np.all(np.isfinite(np.asarray(model["value"], float))):
                    raise ValueError("nonfinite mean")
                if kind == "ridge":
                    if (np.asarray(model["center"]).shape != (8,) or
                            np.asarray(model["scale"]).shape != (8,) or
                            np.any(np.asarray(model["scale"], float) <= 0) or
                            any(not np.all(np.isfinite(np.asarray(model[k], float)))
                                for k in ("center", "scale", "coef", "intercept")) or
                            np.asarray(model["coef"], float).shape != ((8, 2) if width == 2 else (8,)) or
                            np.asarray(model["intercept"], float).shape != shape):
                        raise ValueError("invalid ridge")
        def finite(value):
            if isinstance(value, dict):
                return all(finite(v) for v in value.values())
            if isinstance(value, list):
                return all(finite(v) for v in value)
            return not isinstance(value, (int, float)) or math.isfinite(value)
        if not finite(data):
            raise ValueError("nonfinite corrector")
        return Corrector(data["skills"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError, OverflowError):
        return Corrector()
