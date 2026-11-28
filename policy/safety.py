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
BOX = {"z_min": -0.20, "y_max": 0.45, "y_min": -0.60, "x_min": -0.50, "x_max": 0.95}
BOX_MARGIN = 0.03               # m
J1_RANGE = (HOME_Q[0] - math.radians(90.0), HOME_Q[0] + math.radians(90.0))
J3_RANGE = (math.radians(-160.0), math.radians(-30.0))
JOINT_MARGIN = math.radians(3.0)
MAX_GAP = 0.03                  # m: how far the commanded flange may run ahead of the measured one at a chunk start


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
    if not (J1_RANGE[0] + JOINT_MARGIN <= q[0] <= J1_RANGE[1] - JOINT_MARGIN):
        return False
    if not (J3_RANGE[0] + JOINT_MARGIN <= q[2] <= J3_RANGE[1] - JOINT_MARGIN):
        return False
    p = joint_origins(q)
    m = BOX_MARGIN
    return bool((p[:, 2] >= BOX["z_min"] + m).all() and (p[:, 1] <= BOX["y_max"] - m).all()
                and (p[:, 1] >= BOX["y_min"] + m).all() and (p[:, 0] >= BOX["x_min"] + m).all()
                and (p[:, 0] <= BOX["x_max"] - m).all())


def limit_step(q, delta):
    """Scale one joint step so the flange moves at most MAX_FLANGE_SPEED * DT, and refuse steps that would leave the
    box / joint ranges. Returns (safe_delta, ok); ok is False when the step had to be dropped."""
    q = np.asarray(q, dtype=float)
    delta = np.asarray(delta, dtype=float)
    p0 = flange(q)
    for _ in range(3):  # the map is nonlinear: shrink until it fits
        travel = float(np.linalg.norm(flange(q + delta) - p0))
        if travel <= MAX_FLANGE_SPEED * DT or travel == 0.0:
            break
        delta = delta * (0.97 * MAX_FLANGE_SPEED * DT / travel)
    if inside(q) and not inside(q + delta):  # never step from inside the limits to outside them
        return np.zeros(6), False
    return delta, True


def limit_gap(target, delta, measured, k: int):
    """Keep the commanded flange within MAX_GAP (+ the travel allowed in k+1 steps) of the measured flange.

    When contact holds the arm back, the commanded target would otherwise keep moving ahead; the arm then snaps to
    catch up once it slips free, which is what trips the 0.6 m/s stop (and it presses hard into the fixture).
    Returns the step to send: delta itself, a shrunk delta, or a step back toward the measured joints."""
    target = np.asarray(target, dtype=float)
    delta = np.asarray(delta, dtype=float)
    p_meas = flange(measured)
    allowed = MAX_GAP + MAX_FLANGE_SPEED * DT * (k + 1)
    for scale in (1.0, 0.5, 0.25, 0.0):
        if np.linalg.norm(flange(target + scale * delta) - p_meas) <= allowed:
            return scale * delta
    back = np.clip(np.asarray(measured, dtype=float) - target, -0.05, 0.05)  # already too far ahead: pull back
    back, _ = limit_step(target, back)
    return back
