"""Keep the policy inside the real UR12e's safety limits (contestants/SAFETY.md), which now end a repetition
as a protective stop in practice and judged runs:

    flange (tool0) speed <= 0.6 m/s          -> we cap each 50 ms step's flange travel at MAX_FLANGE_SPEED
    every UR joint origin inside the box     -> we stop the chunk before a step that would leave it (with a margin)
    J1 in HOME +- 90 deg, J3 in [-160, -30]  -> same, with a margin

Pure numpy, no simulator needed: forward kinematics from the UR12e's standard DH parameters, in the robot base
frame (UR base_link: +x toward the table, +y to the robot's left, z up), checked against the organisers' engine.
"""
from __future__ import annotations

import math

import numpy as np

# UR12e DH parameters (Universal Robots). Base frame = UR base_link.
_D = (0.1807, 0.0, 0.0, 0.17415, 0.11985, 0.11655)
_A = (0.0, -0.6127, -0.57155, 0.0, 0.0, 0.0)
_ALPHA = (math.pi / 2, 0.0, 0.0, math.pi / 2, -math.pi / 2, 0.0)

HOME_Q = (-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307)
DT = 0.05                       # one control step
MAX_FLANGE_SPEED = 0.45         # m/s; the stop is at 0.6, the engine checks every 5 ms substep
MAX_FLANGE_GAP = 0.03           # m between measured flange and estimated commanded flange
BOX = {"z_min": -0.20, "y_max": 0.45, "y_min": -0.60, "x_min": -0.50, "x_max": 0.95}
BOX_MARGIN = 0.03               # m
Y_MIN_MARGIN = 0.012            # m; parts spawn down to y=-0.587, stop is at -0.60
J1_RANGE = (HOME_Q[0] - math.radians(90.0), HOME_Q[0] + math.radians(90.0))
J3_RANGE = (math.radians(-160.0), math.radians(-30.0))
JOINT_MARGIN = math.radians(3.0)


def _dh(theta: float, i: int) -> np.ndarray:
    ct, st = math.cos(theta), math.sin(theta)
    ca, sa = math.cos(_ALPHA[i]), math.sin(_ALPHA[i])
    return np.array([[ct, -st * ca, st * sa, _A[i] * ct],
                     [st, ct * ca, -ct * sa, _A[i] * st],
                     [0.0, sa, ca, _D[i]],
                     [0.0, 0.0, 0.0, 1.0]])


def joint_origins(q) -> np.ndarray:
    """Base-frame origins of the 6 DH frames after each joint (the last one is the flange, tool0). Shape (6, 3)."""
    T = np.eye(4)
    pts = []
    for i in range(6):
        T = T @ _dh(float(q[i]), i)
        pts.append(T[:3, 3].copy())
    pts = np.array(pts)
    pts[:, :2] *= -1.0  # DH "base" -> ROS base_link: rotated 180 deg about z
    return pts


def flange(q) -> np.ndarray:
    return joint_origins(q)[-1]


def inside(q) -> bool:
    """True if q keeps every joint origin inside the box and J1/J3 inside their ranges, with margins."""
    return bool((_clearance(q, joint_origins(q)) >= 0).all())


def _clearance(q, p):
    m = BOX_MARGIN
    x, y, z = p.T
    return np.array([z.min() - (BOX["z_min"] + m), (BOX["y_max"] - m) - y.max(),
                     y.min() - (BOX["y_min"] + Y_MIN_MARGIN), x.min() - (BOX["x_min"] + m),
                     (BOX["x_max"] - m) - x.max(),
                     q[0] - (J1_RANGE[0] + JOINT_MARGIN), (J1_RANGE[1] - JOINT_MARGIN) - q[0],
                     q[2] - (J3_RANGE[0] + JOINT_MARGIN), (J3_RANGE[1] - JOINT_MARGIN) - q[2]])


def limit_step(q, delta):
    """Scale one joint step so the flange moves at most MAX_FLANGE_SPEED * DT, and refuse steps that would leave the
    box / joint ranges. Returns (safe_delta, ok); ok is False when the step had to be dropped."""
    q = np.asarray(q, dtype=float)
    delta = np.asarray(delta, dtype=float)
    origins = joint_origins(q)
    minimum = np.minimum(_clearance(q, origins), 0.0)
    for _ in range(4):
        end = q + delta
        end_origins = joint_origins(end)
        travel = np.linalg.norm(end_origins[-1] - origins[-1])
        if travel <= MAX_FLANGE_SPEED * DT:
            if (_clearance(end, end_origins) >= minimum).all():
                return delta, True
            break
        delta = delta * (0.97 * MAX_FLANGE_SPEED * DT / travel)
    return np.zeros_like(delta), False


def cap_target_gap(commanded, delta, measured_flange):
    """Return a shortened step and whether to end the chunk for fresh proprioception."""
    if np.linalg.norm(flange(commanded + delta) - measured_flange) <= MAX_FLANGE_GAP:
        return delta, False
    for _ in range(5):
        delta = delta * 0.5
        if np.linalg.norm(flange(commanded + delta) - measured_flange) <= MAX_FLANGE_GAP:
            safe_delta, ok = limit_step(commanded, delta)
            if ok and np.linalg.norm(flange(commanded + safe_delta) - measured_flange) <= MAX_FLANGE_GAP:
                return safe_delta, True
    return np.zeros_like(delta), True


def recover_target(measured, commanded, max_joint_delta):
    """When the flange lags beyond the gap, move the accumulated command back toward the arm."""
    measured_flange = flange(measured)
    gap = np.linalg.norm(flange(commanded) - measured_flange)
    if gap <= MAX_FLANGE_GAP:
        return None
    delta, ok = limit_step(commanded, np.clip(measured - commanded, -max_joint_delta, max_joint_delta))
    if not ok or np.linalg.norm(flange(commanded + delta) - measured_flange) >= gap:
        return np.zeros_like(delta)
    return delta
