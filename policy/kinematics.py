"""FK / IK for the UR12e + Robotiq 2F-140 in the Reality Check cell. numpy + stdlib only.

Constants were extracted from the bundle's COMPILED MjModel by
sim_tools/extract_kinematics.py (engine/rc_engine/embodiment.py: ur12e.xml + 2f140.xml
attached at the tool_mount frame). Base frame = UR base_link, z up; the tabletop is
TABLE_Z = -0.187. Frames: gripperframe site +z = approach, +y = finger opening.
"""
from __future__ import annotations

import math

import numpy as np

TABLE_Z = -0.187
HOME_Q = np.array([-2.932028, -1.278959, -2.076159, -1.365526, 1.570474, 0.615173307])
JOINT_LO = np.array([-6.28319] * 2 + [-2.792526803190927] + [-6.28319] * 3)
JOINT_HI = np.array([6.28319] * 2 + [2.792526803190927] + [6.28319] * 3)
STEP_LIMIT = 0.05  # rad per 20 Hz control step

# Fixed body between base_link and the first joint: base_link_inertia, Rz(180 deg).
_FIXED_HEAD = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0))
# Per joint: (body local pos, body local quat wxyz) then a hinge about +z.
# Bodies: shoulder_link, upper_arm_link, forearm_link, wrist_1_link, wrist_2_link,
# wrist_3_link (ur12e.xml, compiled).
_LINKS = (
    ((0.0, 0.0, 0.1807), (1.0, 0.0, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (0.7071067811865475, 0.7071067811865475, 0.0, 0.0)),
    ((-0.6127, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
    ((-0.57155, 0.0, 0.17415), (1.0, 0.0, 0.0, 0.0)),
    ((0.0, -0.11985, -2.45816e-11), (0.7071067811865475, 0.7071067811865475, 0.0, 0.0)),
    ((0.0, 0.11655, -2.39048e-11), (0.7071067811865475, -0.7071067811865475, 0.0, 0.0)),
)
# Fixed bodies after the last joint: flange, then tool0 (ur12e.xml compiled).
_FIXED_TAIL = (
    ((0.0, 0.0, 0.0), (0.5, -0.5, -0.5, -0.5)),   # flange
    ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5, 0.5)),     # tool0
)
# tool0 -> gripperframe site and tool0 -> wrist camera, flattened through the
# tool_mount frame (embodiment.py TOOL_MOUNT_YAW, GRIPPER_SPACER_M, WRIST_CAMERA_*).
T_TOOL0_GRIPPERFRAME = np.array([
    [0.38268343, -0.92387953, 0.0, 0.0],
    [0.92387953, 0.38268343, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.1314],
    [0.0, 0.0, 0.0, 1.0]])
T_TOOL0_WRISTCAM = np.array([
    [0.92387953, -0.35355388, -0.14644543, -0.0551443],
    [-0.38268343, -0.85355457, -0.35355053, -0.09654634],
    [-0.0, 0.38268034, -0.92388081, 0.0649],
    [0.0, 0.0, 0.0, 1.0]])
WRIST_FOVY = 61.1

# Arm collision capsules from embodiment._apply_arm_collisions, in link-local frames as
# (segment end A, segment end B, radius). Cylinders become their axis segment.
_CAPSULES = (
    (0, ((0.0, 0.0, -0.07), (0.0, 0.0, 0.07)), 0.078),            # shoulder
    (1, ((0.0, 0.0, 0.01), (0.0, 0.0, 0.15)), 0.075),             # upper_arm joint
    (1, ((-0.08, 0.0, 0.1762), (-0.54, 0.0, 0.1762)), 0.065),     # upper_arm tube
    (2, ((-0.08, 0.0, 0.04), (-0.48, 0.0, 0.04)), 0.048),         # forearm
    (3, ((0.0, -0.02, 0.0), (0.0, -0.10, 0.0)), 0.045),           # wrist_1
    (4, ((0.0, 0.02, 0.0), (0.0, 0.08, 0.0)), 0.042),             # wrist_2
    (5, ((0.0, 0.0, -0.05), (0.0, 0.0, 0.0)), 0.045),             # wrist_3 cylinder
)


def _qmat(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _T(pos, quat) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = _qmat(quat)
    T[:3, 3] = pos
    return T


def _rz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    return T


def fk_links(q: np.ndarray) -> list[np.ndarray]:
    """4x4 base-frame transforms of the six link bodies (index = joint index)."""
    Ts = []
    T = _T(*_FIXED_HEAD)
    for (pos, quat), qi in zip(_LINKS, q):
        T = T @ _T(pos, quat) @ _rz(qi)
        Ts.append(T.copy())
    return Ts


def fk_tool0(q: np.ndarray) -> np.ndarray:
    T = fk_links(q)[-1]
    for pos, quat in _FIXED_TAIL:
        T = T @ _T(pos, quat)
    return T


def fk_gripper(q: np.ndarray) -> np.ndarray:
    """4x4 base transform of the gripperframe site (palm: +z approach, +y finger open)."""
    return fk_tool0(q) @ T_TOOL0_GRIPPERFRAME


def wrist_camera_pose(q: np.ndarray) -> np.ndarray:
    """4x4 base transform of the wrist camera (cols = cam x,y,z axes in base)."""
    return fk_tool0(q) @ T_TOOL0_WRISTCAM


def capsule_clearance(q: np.ndarray, margin: float = 0.005) -> float:
    """Lowest point of the arm capsules above the table: min z - radius - TABLE_Z.
    Positive means clear by that much; compare against `margin`."""
    Ts = fk_links(q)
    lo = math.inf
    for idx, (a, b), r in _CAPSULES:
        T = Ts[idx]
        pa, pb = T[:3, :3] @ np.asarray(a) + T[:3, 3], T[:3, :3] @ np.asarray(b) + T[:3, 3]
        for t in np.linspace(0.0, 1.0, 5):
            lo = min(lo, (pa * (1 - t) + pb * t)[2] - r - TABLE_Z)
    return lo


def pad_fixture_clearance(pose: np.ndarray, fixture: tuple, opening: float | np.ndarray) -> float:
    """Approximate pad capsule clearance from the oriented fixture footprint box."""
    xy, yaw, half = fixture
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
    centre = np.array([xy[0], xy[1], TABLE_Z + 0.115 / 2])
    extent = np.array([half[0], half[1], 0.115 / 2])
    # The pad faces are 27 x 65 mm (2f140.xml); model each as a capsule.
    radius = math.hypot(0.0135, 0.00375) + 0.005
    spacing = 0.00375 + 0.07 * np.clip(np.asarray(opening, float).reshape(-1), 0, 1)
    y = np.repeat(np.concatenate([-spacing, spacing]), 14)
    z = np.tile(np.linspace(0.043, 0.108, 14), 2 * len(spacing))
    local = np.column_stack((np.zeros(len(y)), y, z))
    points = local @ pose[:3, :3].T + pose[:3, 3]
    d = np.abs((points - centre) @ rot.T) - extent
    signed = np.linalg.norm(np.maximum(d, 0.0), axis=1) + np.minimum(np.max(d, axis=1), 0.0)
    return float(np.min(signed)) - radius


def _pose_err(T_cur: np.ndarray, T_des: np.ndarray) -> np.ndarray:
    Rc, Rd = T_cur[:3, :3], T_des[:3, :3]
    e = np.empty(6)
    e[:3] = T_des[:3, 3] - T_cur[:3, 3]
    e[3:] = 0.5 * (np.cross(Rc[:, 0], Rd[:, 0]) + np.cross(Rc[:, 1], Rd[:, 1])
                   + np.cross(Rc[:, 2], Rd[:, 2]))
    return e


def target_pose(pos: np.ndarray, approach: np.ndarray, grip_dir: np.ndarray) -> np.ndarray:
    """Desired gripperframe 4x4: +z = approach, +y as close to grip_dir as possible."""
    z = np.asarray(approach, float)
    z /= np.linalg.norm(z)
    y = np.asarray(grip_dir, float)
    y -= z * (y @ z)
    if np.linalg.norm(y) < 1e-6:  # grip direction parallel to approach: pick any
        y = np.cross(z, [1.0, 0.0, 0.0])
        if np.linalg.norm(y) < 1e-6:
            y = np.cross(z, [0.0, 1.0, 0.0])
    y /= np.linalg.norm(y)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([np.cross(y, z), y, z])
    T[:3, 3] = pos
    return T


def ik(q0: np.ndarray, T_des: np.ndarray, iters: int = 200, tol: float = 1e-4,
       damping: float = 0.02, step: float = 0.4,
       clearance_margin: float = 0.005, fixture: tuple | None = None,
       opening: float = 1.0, diagnostics: dict | None = None) -> np.ndarray | None:
    """Damped least squares IK seeded at q0 (stays on that branch). Numerical Jacobian.
    Returns a joint vector in limits passing the capsule clearance check, or None."""
    q = np.clip(np.asarray(q0, float), JOINT_LO, JOINT_HI).copy()
    h = 1e-4
    for _ in range(iters):
        e = _pose_err(fk_gripper(q), T_des)
        if np.linalg.norm(e[:3]) < tol and np.linalg.norm(e[3:]) < 5 * tol:
            break
        J = np.empty((6, 6))
        for j in range(6):
            dq = q.copy()
            dq[j] += h
            J[:, j] = (e - _pose_err(fk_gripper(dq), T_des)) / h  # pose Jacobian
        dq = J.T @ np.linalg.solve(J @ J.T + damping * damping * np.eye(6), e)
        n = np.linalg.norm(dq)
        if n > step:
            dq *= step / n
        q = np.clip(q + dq, JOINT_LO, JOINT_HI)
    actual = fk_gripper(q)
    e = _pose_err(actual, T_des)
    if diagnostics is not None:
        relative = actual[:3, :3].T @ T_des[:3, :3]
        diagnostics.update(position_error_m=float(np.linalg.norm(e[:3])),
                           orientation_error_deg=math.degrees(math.acos(
                               float(np.clip((np.trace(relative) - 1) / 2, -1, 1)))),
                           pad_clearance_m=None if fixture is None else
                           pad_fixture_clearance(actual, fixture, opening))
    if np.linalg.norm(e[:3]) > 0.005 or np.linalg.norm(e[3:]) > 0.08:
        return None
    if fixture is not None:
        relative = actual[:3, :3].T @ T_des[:3, :3]
        angle = math.acos(float(np.clip((np.trace(relative) - 1) / 2, -1, 1)))
        if angle > 0.08:
            return None
    if capsule_clearance(q) < clearance_margin:
        return None
    if fixture is not None and pad_fixture_clearance(fk_gripper(q), fixture, opening) < 0:
        return None
    return q


CONTROL_DT = 0.05  # 20 Hz
TCP_SAFE_SPEED = 0.35  # m/s commanded tool0 cap; the box stops the episode at 0.6 actual


def tool0_jacobian(q: np.ndarray, h: float = 1e-4) -> np.ndarray:
    """3x6 translational Jacobian of the tool0 origin (the safety-box speed body)."""
    J = np.empty((3, 6))
    p0 = fk_tool0(q)[:3, 3]
    for j in range(6):
        dq = np.asarray(q, float).copy()
        dq[j] += h
        J[:, j] = (fk_tool0(dq)[:3, 3] - p0) / h
    return J


def waypoints(q_from: np.ndarray, q_to: np.ndarray, max_step: float = STEP_LIMIT,
              gripper: float | None = None,
              tcp_speed: float = TCP_SAFE_SPEED) -> list[dict]:
    """Joint-space interpolation q_from -> q_to at <= max_step rad/joint/step and
    <= tcp_speed m/s at tool0. Returns {"values": [...6 deltas], "gripper": g} actions."""
    q_from, q_to = np.asarray(q_from, float), np.asarray(q_to, float)
    n = max(1, int(np.ceil(np.max(np.abs(q_to - q_from)) / max_step)))
    if tcp_speed:
        # Worst-case commanded tool0 speed: sample the Jacobian along the segment.
        dq = (q_to - q_from) / n
        v = max(float(np.linalg.norm(tool0_jacobian(q_from + (q_to - q_from) * t) @ dq))
                for t in (0.2, 0.5, 0.8, 1.0)) / CONTROL_DT
        if v > tcp_speed:
            n = int(np.ceil(n * v / tcp_speed))
    return [{"values": ((q_from + (q_to - q_from) * (k + 1) / n)
                        - (q_from + (q_to - q_from) * k / n)).tolist(),
             "gripper": gripper} for k in range(n)]
