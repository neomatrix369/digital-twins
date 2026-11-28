"""Pure oracle start-state geometry and seed parsing."""
from __future__ import annotations

import math

import numpy as np

from policy import kinematics as kin


def parse_seeds(text: str) -> list[int]:
    result = []
    for item in text.split(","):
        bounds = item.split("-")
        if len(bounds) == 1:
            lo = hi = int(bounds[0])
        elif len(bounds) == 2:
            lo, hi = map(int, bounds)
        else:
            raise ValueError("expected seed numbers or inclusive ranges")
        if lo < 0 or hi < lo:
            raise ValueError("invalid seed range")
        result.extend(range(lo, hi + 1))
    return list(dict.fromkeys(result))


def classify(pos: np.ndarray, rot: np.ndarray, part, top_z_world: float | None = None
             ) -> tuple[str, np.ndarray, float, float]:
    """GT start state -> (state, base-frame grasp xy, grip yaw, fingertip z)."""
    axis = rot[:, 0] if part.shape == "bolt" else rot[:, 2]
    az = float(axis[2])
    xy = np.array(pos[:2])
    if part.shape == "washer":
        return "washer", xy, math.atan2(axis[1], axis[0]), kin.TABLE_Z + 0.002
    if abs(az) > math.cos(math.radians(10)):
        tip_z = (top_z_world + kin.TABLE_Z - 0.045 if top_z_world is not None
                 else kin.TABLE_Z + 0.05)
        return "standing", xy, 0.0, tip_z
    if abs(az) > math.sin(math.radians(15)):
        head = pos + axis * part.head_local_x
        tip = pos + axis * part.tip_x
        g = 0.5 * (head + tip)
        yaw = math.atan2(axis[1], axis[0]) + math.pi / 2
        return "leaning", np.array(g[:2]), yaw, float(g[2]) - 0.5 * part.diameter
    return "lying", xy, math.atan2(axis[1], axis[0]) + math.pi / 2, \
        kin.TABLE_Z + 0.5 * float(part.diameter)
