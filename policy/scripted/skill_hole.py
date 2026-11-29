"""Bolt -> hole skill: a bolt lying on the table ends up standing head-up in its bore.

How (no digital twin; deterministic, from one survey detection + the fixture pose):
1. grasp: top-down, fingers across the bolt, the pads on its HEAD (the head end comes from the survey's head_yaw);
   pads close on the hex. The closed gripper width tells head (across-flats) from shank, so a wrong head_yaw
   (the detector is ~91% right) shows up before we carry anything: `check_grasp` says so and the caller re-plans with
   the head at the other end.
2. carry + re-orient: lift, then move above the bore while turning the gripper 90 deg about its finger axis, so the
   bolt hangs vertical with its head up and the gripper lies horizontal, pointing along the fixture's +x (the gripper
   body over the low tray, only the pad tips over the block).
3. insert: descend straight down until the pads are just above the block top (the shank is then deep in the bore),
   open, retreat straight up. The bolt drops the last ~1-2 cm and its head settles on the bore's chamfer.

Waypoints are absolute joint targets, one per 20 Hz step, as (q, gripper) with gripper 1 open / 0 closed.
"""
from __future__ import annotations

import math

import numpy as np

from . import geom, ik, motion

try:
    from ..safety import inside as _safe, joint_origins
except ImportError:  # pragma: no cover
    from policy.safety import inside as _safe, joint_origins

TABLE_Z = -0.187
GRASP_Z_M16 = -0.0473      # gripperframe height that grasps a lying M16 (head on a flat, axis 12 mm up)
CARRY_Z = 0.15
CLOSE_STEPS, OPEN_STEPS, SETTLE_STEPS = 14, 12, 6
PAD_HALF = 0.0135          # pad half width along the gripper x (vertical once the gripper is horizontal)
PAD_CLEAR = 0.006          # pad bottom above the block top at release
PRE_TIP = 0.02             # bolt tip above the block top before the vertical descent
INSERT_STEP = 0.004        # m per step on the way down into the bore (0.08 m/s)
RELEASE_TIP_DEPTH = 0.004  # bolt tip this far below the block top (inside the 8 mm mouth chamfer) at release
GRASP_IN = 0.002           # grasp this far from the head's centre toward the shank

# kit bolts: shank length, head height, across flats, shank diameter (engine assets/fasteners/manifest.json)
BOLTS = {
    "bore_m16": dict(length=0.05, head=0.01, af=0.024, d=0.016),
    "bore_m24": dict(length=0.07, head=0.015, af=0.036, d=0.024),
    "bore_m30": dict(length=0.10, head=0.0187, af=0.046, d=0.030),
}
BLOCK_TOP_Z = -0.072


def bore_for(det: dict) -> str:
    """Matching bore for a detected bolt, from its top-view length (M16x50 ~60 mm, M24x70 ~85, M30x100 ~119)."""
    L = det["length"]
    return "bore_m16" if L < 0.073 else ("bore_m24" if L < 0.102 else "bore_m30")


def bore_xy(fixture, bore: str) -> np.ndarray:
    fx, fy, fyaw = fixture
    lx, ly = geom.G()["seats_in_fixture_frame"][bore]["local_xy"]
    c, s = math.cos(fyaw), math.sin(fyaw)
    return np.array([fx + c * lx - s * ly, fy + s * lx + c * ly])


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _tool_yaw(q) -> float:
    R = geom.gripperframe(q)[:3, :3]
    return math.atan2(R[1, 1], R[0, 1])


def _log(R) -> np.ndarray:
    c = max(-1.0, min(1.0, 0.5 * (np.trace(R) - 1.0)))
    th = math.acos(c)
    if th < 1e-9:
        return np.zeros(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if math.pi - th < 1e-6:   # 180 deg: axis from the symmetric part
        A = 0.5 * (R + np.eye(3)); k = int(np.argmax(np.diag(A)))
        ax = A[:, k] / math.sqrt(max(A[k, k], 1e-12))
        return ax * th
    return w * th / (2 * math.sin(th))


def _exp(w) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def pose_path(q0, pos1, R1, lin_step: float = 0.01, ang_step: float = 0.04):
    """Gripperframe from where q0 puts it to (pos1, R1): position linear, orientation slerp, IK continued from the
    previous solution (no branch jumps). Every target is checked against the safety box. None if IK fails."""
    T0 = geom.gripperframe(q0)
    p0, R0 = T0[:3, 3], T0[:3, :3]
    w = _log(R0.T @ R1)
    n = max(1, int(math.ceil(max(np.linalg.norm(np.asarray(pos1) - p0) / lin_step, np.linalg.norm(w) / ang_step))))
    q, out = np.asarray(q0, float), []
    for k in range(1, n + 1):
        t = k / n
        qn = ik.solve(p0 + (np.asarray(pos1) - p0) * t, R0 @ _exp(w * t), q)
        if qn is None or not _safe(qn):
            return None
        out += motion.joint_path(q, qn)
        q = qn
    return out


def _hold(path, q, n, g):
    path += [(np.asarray(q, float), g)] * n


def plan_grasp(q0, det: dict, bore: str | None = None, head_flip: bool = False, other_heading: bool = False,
               z_off: float = 0.0, *, at_tip: float | None = None):
    """Top-down grasp on the bolt head, or on the shank `at_tip` metres from its tip."""
    bore = bore or bore_for(det)
    b = BOLTS[bore]
    hd = det["head_yaw"] + (math.pi if head_flip else 0.0)
    h = np.array([math.cos(hd), math.sin(hd)])
    key = "tail_end" if head_flip else "head_end"      # flipped: the head is at the other end of the footprint
    head_end = np.asarray(det[key], float) if key in det else np.asarray(det["xy"], float) + h * 0.5 * det["length"]
    gx, gy = head_end - h * (0.5 * b["head"] + GRASP_IN)
    if at_tip is not None:
        tkey = "head_end" if head_flip else "tail_end"
        tip_end = np.asarray(det[tkey], float) if tkey in det else np.asarray(det["xy"], float) - h * 0.5 * det["length"]
        gx, gy = tip_end + h * at_tip
    # fingers across the bolt; of the two symmetric headings take the one with the head along the gripper's +x
    # (sigma = +1): the re-oriented, head-up pose is then reachable for every bore and fixture yaw we tried
    yaws = sorted((hd + math.pi / 2, hd - math.pi / 2), key=lambda v: -float(ik.rot_topdown(v)[:2, 0] @ h))
    if other_heading:          # retry: the other symmetric heading first (sigma -1)
        yaws = yaws[::-1]
    axis_h = 0.5 * b["af"] if at_tip is None else 0.5 * b["d"] + 0.001
    z = GRASP_Z_M16 + (axis_h - 0.012) + z_off
    for yaw in yaws:     # sigma = +1 first; the other heading when that path would leave the safety limits
        R = ik.rot_topdown(yaw)
        a = motion.move_to(q0, [gx, gy, CARRY_Z], R)
        down = motion.cart_path(a[-1], [gx, gy, z], R) if a else None
        if down and all(_safe(q) for q in a + down):
            break
    else:
        return None
    sigma = 1.0 if float(R[:2, 0] @ h) > 0 else -1.0          # head along +x or -x of the gripper
    path = [(q, 1.0) for q in a + down]
    _hold(path, down[-1], SETTLE_STEPS, 1.0)
    _hold(path, down[-1], CLOSE_STEPS, 0.0)
    # no lift: the caller reads the gripper here (head / shank / nothing) and may probe along the bolt first
    # d: gripperframe -> bolt axis along the approach; grasp_u: grasp point above the bearing face (under the head)
    info = dict(bore=bore, sigma=sigma, d=float(z - (TABLE_Z + axis_h)), grasp_u=0.5 * b["head"] - GRASP_IN,
                head_yaw=hd, xy=(float(gx), float(gy)), z=float(z), R=R, probes=0)
    if at_tip is not None:
        info["at_tip"] = at_tip
    return path, info


PROBE_STEP = 0.012         # m toward the head per probe after a grasp that closed on the shank
MAX_PROBES = 5             # 60 mm: past the end of an M24 shank
INWARD_STEP = 0.016        # m back along the bolt when an initial head grasp closes on nothing
MAX_INWARD_PROBES = 3      # 48 mm: covers shadow overshoot past the head end


def plan_probe(q0, info: dict, step: float = PROBE_STEP, count_probe: bool = True):
    """Open, rise a little, move `step` along the (believed) head direction, close again. Positive `step` probes from
    the shank toward the head; negative `step` steps inward from an overshot head end."""
    R, z = info["R"], info["z"]
    h = np.array([math.cos(info["head_yaw"]), math.sin(info["head_yaw"])])
    gx, gy = np.asarray(info["xy"]) + h * step
    path = []
    _hold(path, q0, OPEN_STEPS, 1.0)
    up = motion.cart_path(q0, list(np.asarray(info["xy"])) + [z + 0.02], R)
    over = motion.cart_path(up[-1], [gx, gy, z + 0.02], R) if up else None
    down = motion.cart_path(over[-1], [gx, gy, z], R) if over else None
    if not down or not all(_safe(q) for q in up + over + down):
        return None
    path += [(q, 1.0) for q in up + over + down]
    _hold(path, down[-1], SETTLE_STEPS, 1.0)
    _hold(path, down[-1], CLOSE_STEPS, 0.0)
    info.update(xy=(float(gx), float(gy)))
    if count_probe:
        info["probes"] = info["probes"] + 1
    else:
        info["inward"] = info.get("inward", 0) + 1
    return path


def plan_release(q0, info: dict, rise: float = 0.06):
    """Open where we are and rise (give up on this grasp)."""
    path = []
    _hold(path, q0, OPEN_STEPS, 1.0)
    up = motion.cart_path(q0, list(np.asarray(info["xy"])) + [info["z"] + rise], info["R"]) or []
    return path + [(q, 1.0) for q in up]


INSPECT_Z = 0.10           # gripperframe height for the close-up look at the bolt (survey is at 0.40)


def inspect_path(q0, xy, z: float = INSPECT_Z, allow_rotate: bool = False):
    """Joint path to a top-down pose whose wrist camera looks straight at xy from close by (sharper length, ends and
    head direction than the survey). None if IK fails."""
    R0 = geom.gripperframe(q0)[:3, :3]
    target = np.array([xy[0], xy[1]], float)
    dyaws = (0.0, math.pi, math.pi / 2, -math.pi / 2) if allow_rotate else (0.0,)
    for dyaw in dyaws:
        c, s = math.cos(dyaw), math.sin(dyaw)
        R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) @ R0
        g = target.copy()
        q = np.asarray(q0, float)
        for _ in range(3):              # the camera sits off the tool axis and looks back: shift until its centre ray hits xy
            qs = ik.solve([g[0], g[1], z], R, q)
            if qs is None:
                break
            T = geom.wrist_camera(qs)
            hit = geom.to_plane(T, geom.focal("wrist"), np.array([[320.0, 200.0]]), TABLE_Z + 0.01)[0, :2]
            g = g + (target - hit)
            q = qs
        else:
            qs = ik.solve([g[0], g[1], z], R, q)
            if qs is None or not _safe(qs):
                continue
            path = motion.joint_path(q0, qs)
            if all(_safe(p) for p in path):
                return path
    return None


def head_in_grip(grip: float, bore: str) -> bool | None:
    """From the closed gripper reading: did the pads close on the head (True) or the shank (False)? None = unsure."""
    b = BOLTS[bore]
    w = grip_width(grip)
    if w < 0.5 * b["d"] or grip > 0.9:       # nothing between the pads, or the gripper never closed
        return None
    return w > 0.5 * (b["af"] + b["d"])


# closed gripper reading -> width held (m), measured in the engine: nothing 0.073, M16 shank 0.144, M16 head
# (24 mm across flats) 0.214-0.218, M24 head (36) 0.327, M30 head (46) 0.405
_HEAD_GRIP = {"bore_m16": 0.216, "bore_m24": 0.327, "bore_m30": 0.405}
_GRIP_TABLE = [(0.073, 0.0), (0.144, 0.016)] + [(grip, BOLTS[bore]["af"]) for bore, grip in _HEAD_GRIP.items()]


def grip_width(grip: float) -> float:
    xs = [g for g, _ in _GRIP_TABLE]; ys = [w for _, w in _GRIP_TABLE]
    if grip > xs[-1]:          # beyond the widest measured head: extrapolate (a clamp would read 'M30 head')
        return float(ys[-1] + (grip - xs[-1]) * (ys[-1] - ys[-2]) / (xs[-1] - xs[-2]))
    return float(np.interp(grip, xs, ys))


# approach headings to try, relative to the fixture's +x (gripper body back over the low tray), in order of preference
DPSI_DEG = (40, 30, 50, 20, 60, -60, -50, 10, 0, -10, -20, -30, -40, 70, 80, -70, -80)
_SEEDS = np.random.default_rng(7).uniform(-1, 1, (24, 6)) * np.array([1.0, 0.8, 0.7, 3.0, 2.0, 3.0])


def _final_qs(q, P, R, n_max: int = 4):
    """Distinct safe IK solutions for (P, R) (continued from q, then from fixed seeds around q), nearest q first.
    The wrist joints take the copy (mod 2 pi) nearest q, kept inside the UR12e [-2 pi, 2 pi] joint limits."""
    sols = []
    lim = 2.0 * math.pi - 0.05
    for dq in [np.zeros(6)] + list(_SEEDS):
        qs = ik.solve(P, R, np.asarray(q) + dq, iters=200)
        if qs is None:
            continue
        for j in (3, 4, 5):
            v = q[j] + _wrap(qs[j] - q[j])
            if v > lim:
                v -= 2.0 * math.pi
            elif v < -lim:
                v += 2.0 * math.pi
            qs[j] = v
        if not _safe(qs) or any(np.abs(qs - o).max() < 0.05 for o in sols):
            continue
        sols.append(qs)
        if len(sols) >= n_max:
            break
    return sorted(sols, key=lambda v: float(np.abs(v - q).max()))


def _joint_move_safe(q0, q1, max_step: float = motion.MAX_JOINT_STEP):
    path = motion.joint_path(q0, q1, max_step)
    return path if all(_safe(p) for p in path) else None


# what a closed grip of a given width can be: (lo, hi, centre m, bolt size, on the head?). A hex head reads between
# its across-flats and across-corners width (1.155 x), a shank about its diameter.
_GRIP_KINDS = ([(BOLTS[k]["d"] - 0.003, BOLTS[k]["d"] + 0.003, BOLTS[k]["d"], k, False) for k in BOLTS]
               + [(BOLTS[k]["af"] - 0.004, BOLTS[k]["af"] * 1.155 + 0.002, BOLTS[k]["af"], k, True) for k in BOLTS])
BORE_D = {"bore_m16": 0.020, "bore_m24": 0.028, "bore_m30": 0.035}
SIZE_ORDER = ("bore_m16", "bore_m24", "bore_m30")


def classify_grip(grip: float, prior: str):
    """(bolt size, on the head?) for a closed grip, or None (nothing / never closed / nothing like a bolt). 24 mm is
    an M16 head or an M24 shank, ~30-33 mm an M30 shank or an M24 head: `prior` (the expected size) breaks ties."""
    w = grip_width(grip)
    if grip > 0.9 or w < 0.010:
        return None
    hits = [c for c in _GRIP_KINDS if c[0] <= w <= c[1]]
    if not hits:
        return None
    best = min(hits, key=lambda c: (c[3] != prior, abs(c[2] - w)))
    return best[3], best[4]


def fits(bolt: str, seat: str) -> bool:
    """A bolt can stand in a bore: shank narrower than the bore, head wider (else it falls in), not too long."""
    b = BOLTS[bolt]
    depth = {"bore_m16": 0.055, "bore_m24": 0.075, "bore_m30": 0.105}[seat]
    return b["d"] < BORE_D[seat] and b["af"] > BORE_D[seat] and b["length"] <= depth


def set_bolt(info: dict, bolt: str) -> dict:
    """Re-derive the grasp geometry that depends on the bolt size (the grasp height z stays what was commanded)."""
    if bolt != info["bore"]:
        b = BOLTS[bolt]
        info.update(bore=bolt, d=float(info["z"] - (TABLE_Z + 0.5 * b["af"])), grasp_u=0.5 * b["head"] - GRASP_IN)
    return info


def size_from_grip(info: dict, grip: float) -> dict:
    """The held head's width names the bolt more reliably than the top-view length: re-pick the bore (and the
    grasp geometry that depends on it) when they disagree. Returns info (updated in place)."""
    w = grip_width(grip)
    # never down to M16: a 24 mm grip is an M16 head OR an M24 shank (the length decides); 36 / 46 mm are unique
    bore = min(("bore_m24", "bore_m30"), key=lambda k: abs(BOLTS[k]["af"] - w))
    if abs(BOLTS[bore]["af"] - w) < 0.004 and bore != info["bore"]:
        b = BOLTS[bore]
        info.update(bore=bore, d=float(info["z"] - (TABLE_Z + 0.5 * b["af"])), grasp_u=0.5 * b["head"] - GRASP_IN,
                    resized=True)
    return info


def _lying_tilt(bore: str) -> float:
    """A lying bolt rests on a head flat and its shank tip, so its axis dips toward the tip by this much; the pads
    keep that tilt. (M16 4.2, M24 4.4, M30 4.2 deg)"""
    b = BOLTS[bore]
    return math.atan2(0.5 * (b["af"] - b["d"]), b["length"] + 0.5 * b["head"])


def _ry(t: float) -> np.ndarray:
    c, s_ = math.cos(t), math.sin(t)
    return np.array([[c, 0.0, s_], [0.0, 1.0, 0.0], [-s_, 0.0, c]])


def plan_insert(q0, info: dict, fixture, insert_step: float = INSERT_STEP):
    """From a closed grasp (gripper at q0, just lifted): carry, re-orient head-up, insert into the bore, release,
    retreat. Returns waypoints or None."""
    bore = info["bore"]; b = BOLTS[bore]                      # the bolt's size (its geometry)
    cx, cy = info.get("washer_bore_xy") or bore_xy(fixture, info.get("seat") or bore)
    fyaw = fixture[2]
    d = info["d"]
    below = info["grasp_u"] + b["length"]                      # grasp point above the tip
    # grasp-point heights: pre-insert (tip above the top), release (pad bottom just above the top)
    z_pre = BLOCK_TOP_Z + PRE_TIP + below
    # release with the tip just inside the 8 mm chamfer: held rigidly, a tip a few mm off the axis catches on the
    # chamfer and the pads slide off the head; let go, the chamfer centres the falling bolt
    z_rel = max(BLOCK_TOP_Z - RELEASE_TIP_DEPTH + below, BLOCK_TOP_Z + PAD_CLEAR + PAD_HALF)
    z_rel = min(z_rel, z_pre)
    q_start = np.asarray(q0, float)
    T = geom.gripperframe(q_start)
    z_base = max(CARRY_Z, z_pre)
    for z_high, check_clear in ((z_base, True), (z_base + 0.08, True), (z_base, False)):
        up = motion.cart_path(q_start, list(T[:2, 3]) + [z_high], T[:3, :3])
        if up is None or not all(_safe(p) for p in up):
            continue
        q = up[-1] if up else q_start
        for dpsi in DPSI_DEG:
            psi = fyaw + math.radians(dpsi)
            a = np.array([math.cos(psi), math.sin(psi), 0.0])      # approach (horizontal)
            x = np.array([0.0, 0.0, info["sigma"]])                # head (along sigma * x) points up
            R = np.column_stack([x, np.cross(a, x), a]) @ _ry(-info["sigma"] * _lying_tilt(bore))
            P = lambda z: np.array([cx, cy, z]) - d * a           # gripperframe for a grasp point at (cx, cy, z)
            for qh in _final_qs(q, P(z_high), R):
                chain = _chain(q, qh, P, R, z_high, z_pre, z_rel, insert_step,
                               fixture=fixture if check_clear else None, d=d, below=below, sigma=info["sigma"])
                if chain is None:
                    continue
                carry, down, ins, ret = chain
                info["dpsi"] = dpsi
                qr = (ins or down or carry)[-1]
                out = [(p, 0.0) for p in up + carry + down + ins]
                _hold(out, qr, SETTLE_STEPS, 0.0)
                _hold(out, qr, OPEN_STEPS, 1.0)
                out += [(p, 1.0) for p in ret]
                return out
    return None


def _tray_regrasp(q0, info: dict):
    """Move from a verified head grasp to the middle of the shank while the bolt is still on the table."""
    b = BOLTS[info["bore"]]
    offset = info["grasp_u"] + 0.5 * b["length"]
    tilt = _lying_tilt(info["bore"])
    h = np.array([math.cos(info["head_yaw"]), math.sin(info["head_yaw"])])
    xy = np.asarray(info["xy"]) - offset * h
    grasp = np.array([*xy, info["z"] - offset * math.tan(tilt) - info["d"]])
    up = plan_release(q0, info)
    if len(up) <= OPEN_STEPS or not all(_safe(q) for q, _ in up):
        return None
    pitch = math.radians(30)
    R = info["R"] @ _ry(info["sigma"] * (pitch + tilt))
    target = grasp - info["d"] * R[:, 2]
    above = target + np.array([0.0, 0.0, 0.08])
    over = pose_path(up[-1][0], above, R)
    down = motion.cart_path(over[-1], target, R) if over else None
    if not down or not all(_safe(q) for q in down):
        return None
    out = up + [(q, 1.0) for q in over + down]
    _hold(out, down[-1], SETTLE_STEPS, 1.0)
    _hold(out, down[-1], CLOSE_STEPS, 0.0)
    return out, {**info, "xy": target[:2], "z": target[2], "R": R, "pitch": pitch}


def plan_tray_regrasp(q0, info: dict, fixture, stationary):
    regrasp = _tray_regrasp(q0, info)
    if regrasp is not None:
        return regrasp
    R, z = info["R"], info["z"]
    xy = np.asarray(info["xy"])
    h = np.array([math.cos(info["head_yaw"]), math.sin(info["head_yaw"])])
    offset = info["grasp_u"] + 0.5 * BOLTS[info["bore"]]["length"]
    up = motion.cart_path(q0, [*xy, CARRY_Z], R)
    if not up or not all(_safe(q) for q in up):
        return None
    for shift in ((0.0, 0.10), (0.0, -0.10), (-0.10, 0.0)):
        dest = xy + shift
        middle = dest - offset * h
        if fixture_gap(fixture, middle) < 0.12 or any(math.dist(middle, p) < 0.10 for p in stationary):
            continue
        over = motion.cart_path(up[-1], [*dest, CARRY_Z], R)
        down = motion.cart_path(over[-1], [*dest, z + 0.004], R) if over else None
        if not down or not all(_safe(q) for q in over + down):
            continue
        regrasp = _tray_regrasp(down[-1], {**info, "xy": dest})
        if regrasp is not None:
            path, grasp = regrasp
            return [(q, 0.0) for q in up + over + down] + path, grasp
    return None


def plan_stand_in_tray(q0, info: dict, fixture, tray_xy):
    """Set a bolt down head-first while gripping its shank above the tray walls."""
    depth = info["d"]
    up_z = CARRY_Z
    T = geom.gripperframe(q0)
    up = motion.cart_path(q0, [*T[:2, 3], up_z], T[:3, :3])
    if up is None or not all(_safe(q) for q in up):
        return None
    q = up[-1] if up else q0
    tray = geom.G()["seats_in_fixture_frame"]["tray"]
    b = BOLTS[info["bore"]]
    release_z = tray["floor_z"] + b["head"] + 0.5 * b["length"] + 0.006
    for degrees in (0, 30, -30, 60, -60, 85, -85, 180):
        yaw = fixture[2] + math.radians(degrees)
        approach = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        x = np.array([0.0, 0.0, -info["sigma"]])
        R = np.column_stack([x, np.cross(approach, x), approach]) @ _ry(info["sigma"] * info["pitch"])
        def position(z):
            return np.array([*tray_xy, z]) - depth * R[:, 2]

        for qh in _final_qs(q, position(up_z), R):
            chain = _chain(q, qh, position, R, up_z, release_z + 0.04, release_z, 0.003)
            if chain is None:
                continue
            carry, down, descent, retreat = chain
            release = (descent or down or carry)[-1]
            out = [(p, 0.0) for p in up + carry + down + descent]
            _hold(out, release, SETTLE_STEPS, 0.0)
            _hold(out, release, OPEN_STEPS, 1.0)
            return out + [(p, 1.0) for p in retreat]
    return None


def _carry_clears_fixture(carry, fixture, d: float, below: float, sigma: float) -> bool:
    """Check that the held bolt shank does not clip the fixture block during a joint-space carry arc."""
    for p in carry:
        T = geom.gripperframe(p)
        g = T[:3, 3] + d * T[:3, 2]
        tip = g - sigma * below * T[:3, 0]
        for pt in (tip, 0.5 * (g + tip), g):
            if pt[2] < BLOCK_TOP_Z + 0.015 and fixture_gap(fixture, pt[:2]) < 0.025:
                return False
    return True


def _chain(q, qh, P, R, z_high, z_pre, z_rel, insert_step: float = INSERT_STEP,
           fixture=None, d: float = 0.0, below: float = 0.0, sigma: float = 1.0, *,
           carry_step: float = motion.MAX_JOINT_STEP):
    """carry (joint move to qh), down to the pre-insert height, slow insert, retreat up; None if any part is unsafe."""
    ok = lambda path: path is not None and all(_safe(p) for p in path)
    carry = _joint_move_safe(q, qh, carry_step)
    if carry is None:
        return None
    if fixture is not None and not _carry_clears_fixture(carry, fixture, d, below, sigma):
        return None
    down = motion.cart_path(qh, P(z_pre), R) if z_pre < z_high else []
    if not ok(down):
        return None
    ins = motion.cart_path(down[-1] if down else qh, P(z_rel), R, step=insert_step)
    if not ok(ins):
        return None
    ret = motion.cart_path((ins or down or [qh])[-1], P(z_rel + 0.10), R)
    if not ok(ret):
        return None
    return carry, down, ins, ret


def plan(q0, det: dict, fixture, bore: str | None = None):
    """Both halves at once (no grasp check in between): [grasp segment, insert segment] or None."""
    g = plan_grasp(q0, det, bore)
    if g is None:
        return None
    path, info = g
    ins = plan_insert(path[-1][0], info, fixture)
    if ins is None:
        return None
    return [path, ins]


def tip_from_probes(info: dict, step: float = PROBE_STEP):
    """After closing on the shank at xy - step*h and on nothing at xy (h: the believed head direction), the shank's
    end lies under the trailing half of the pads between the two: return that end point (the TIP: the head is the
    other way). Pads span +-PAD_HALF along the bolt around the grasp point."""
    h = np.array([math.cos(info["head_yaw"]), math.sin(info["head_yaw"])])
    last = np.asarray(info["xy"], float)
    return last - h * (0.5 * step + PAD_HALF)


def det_from_tip(tip, head_yaw: float, bore: str, base: dict) -> dict:
    """A synthetic detection whose head end is a bolt length from `tip` along head_yaw."""
    b = BOLTS[bore]
    h = np.array([math.cos(head_yaw), math.sin(head_yaw)])
    head_end = np.asarray(tip, float) + h * (b["length"] + b["head"])
    d = dict(base)
    d.update(head_yaw=float(head_yaw), head_end=head_end.tolist(), tail_end=list(map(float, tip)),
             xy=(0.5 * (head_end + np.asarray(tip))).tolist())
    return d


# ===================================================================== policy-side runner
# run(policy, goal, obs, joints) is the SEAT_SKILLS entry for bore_m16 / bore_m24 / bore_m30. It drives the policy
# through its own little state machine: the policy only needs a generic phase "skill" that calls
# policy.skill.step(obs, joints, grip) whenever its queue is empty.

MAX_TRIES = 3
AXIS_AGREE = math.radians(25)      # close-up vs survey long axis: beyond this the close-up blob is not trusted
WIDE_SLACK = 0.006                 # closed wider than the head + this: not a clean grasp across the bolt


def _rgb(obs):
    import base64, io
    from PIL import Image
    with Image.open(io.BytesIO(base64.b64decode(obs["images"]["wrist"]))) as im:
        return np.asarray(im.convert("RGB"))


def _axis_diff(a: float, b: float) -> float:
    d = abs(_wrap(a - b)) % math.pi
    return min(d, math.pi - d)


NEAR_FIXTURE = 0.075    # a detected bolt centre this close to the fixture footprint leans on it (on its head)
MAX_LAYDOWNS = 2
EMPTY_GRIP = 0.09          # closed on nothing reads ~0.073
FINGERTIP = 0.13           # closed fingertips below the gripperframe (top-down)
LEAN_DEG = 32.0            # a leaning bolt's axis off vertical (engine: tip-over angle + 3..8 deg)
FACE_CLEAR = 0.02          # gripper centre this far from the block face when grasping a leaning bolt
LAY_ELEV = math.radians(-30)   # bolt direction (grasp -> head) at release: 30 deg below horizontal


def _nearest_face(fixture, xy):
    """Closest point of the fixture footprint outline to xy and the unit normal pointing from xy to it."""
    fx, fy, fyaw = fixture
    c, s_ = math.cos(fyaw), math.sin(fyaw)
    dx, dy = xy[0] - fx, xy[1] - fy
    lx, ly = c * dx + s_ * dy, -s_ * dx + c * dy
    px, py = float(np.clip(lx, -_HALF_FOOT[0], _HALF_FOOT[0])), float(np.clip(ly, -_HALF_FOOT[1], _HALF_FOOT[1]))
    if abs(lx) <= _HALF_FOOT[0] and abs(ly) <= _HALF_FOOT[1]:   # inside: push out through the nearest side
        if _HALF_FOOT[0] - abs(lx) < _HALF_FOOT[1] - abs(ly):
            px = math.copysign(_HALF_FOOT[0], lx)
        else:
            py = math.copysign(_HALF_FOOT[1], ly)
    P = np.array([fx + c * px - s_ * py, fy + s_ * px + c * py])
    n = P - np.asarray(xy, float)
    if np.linalg.norm(n) < 1e-6:
        n = P - np.array([fx, fy])
    return P, n / np.linalg.norm(n)


def plan_upright_grasp(q0, det: dict, bore: str, fixture, leaning: bool):
    """Top-down close well above the table: a lying bolt is never that tall, an upright one is caught by its upper
    shank. Leaning (against the block): fingers along the face, the gripper centre FACE_CLEAR off it, the pads low
    enough to reach the tilted shank. Free standing: fingers along the footprint's long axis (the camera smears a
    tall part radially), the pads just above a lying bolt's top. Returns (path, info) or None."""
    b = BOLTS[bore]
    total = b["length"] + b["head"]
    if leaning:
        P, n = _nearest_face(fixture, det["xy"])
        xy = P - n * FACE_CLEAR
        yaw = math.atan2(n[1], n[0]) + math.pi / 2              # finger axis along the face
        top = total * math.cos(math.radians(LEAN_DEG))
        h_at = top - FACE_CLEAR / math.tan(math.radians(LEAN_DEG))
        h_tip = max(0.006, h_at - 0.015)
        mode = "leaning"
    else:
        xy = np.asarray(det["xy"], float)
        yaw = det.get("axis_yaw", 0.0)
        h_tip = b["af"] + 0.014
        n = None
        mode = "standing"
    R = ik.rot_topdown(yaw)
    z = TABLE_Z + h_tip + FINGERTIP
    a = motion.move_to(q0, [xy[0], xy[1], CARRY_Z], R)
    down = motion.cart_path(a[-1], [xy[0], xy[1], z], R) if a else None
    if not down or not all(_safe(q) for q in a + down):
        return None
    path = [(q, 1.0) for q in a + down]
    _hold(path, down[-1], SETTLE_STEPS, 1.0)
    _hold(path, down[-1], CLOSE_STEPS, 0.0)
    return path, dict(xy=(float(xy[0]), float(xy[1])), z=float(z), R=R, h_tip=float(h_tip), mode=mode,
                      n=None if n is None else n.tolist())


def plan_open_rise(q0, t: dict):
    path = [np.asarray(q0, float)] * OPEN_STEPS
    up = motion.cart_path(q0, [t["xy"][0], t["xy"][1], CARRY_Z], t["R"]) or []
    return path + up


# gripper points (gripperframe coordinates) that must stay above the table when it is tilted: pads/fingertips and
# the body around the coupling
_GRIPPER_PTS = np.array([(x, y, z) for z in (0.135, 0.09, 0.05) for x in (-0.02, 0.02) for y in (-0.045, 0.045)]
                        + [(x, y, z) for z in (0.03, -0.05, -0.13) for x in (-0.07, 0.07) for y in (-0.07, 0.07)])
VIEW_X, VIEW_Y = (0.42, 0.80), (-0.55, -0.10)   # where a laid-down bolt stays in the survey / close-up reach


def _rot_between(a, b) -> np.ndarray:
    a, b = np.asarray(a, float) / np.linalg.norm(a), np.asarray(b, float) / np.linalg.norm(b)
    ax = np.cross(a, b); sn = np.linalg.norm(ax); c = float(a @ b)
    if sn < 1e-9:
        return np.eye(3) if c > 0 else _exp(np.array([1.0, 0, 0]) * math.pi)
    return _exp(ax / sn * math.atan2(sn, c))


def plan_lay_down(q0, t: dict, bore: str, fixture, stationary=()):
    """Holding an upright bolt (head on the table) by its upper shank: lift it clear, turn it so it points 30 deg
    below horizontal, lower it until the head (or the gripper's lowest point) is just above the table and let go:
    it falls over and lies. The heading is searched so that the bolt lands inside VIEW (survey / close-up reach),
    away from the fixture, with every planned target inside the safety limits. Sets t["dest"] (landing centre)."""
    b = BOLTS[bore]
    L = b["length"] + b["head"]
    R, z = t["R"], t["z"]
    gf0 = np.array([t["xy"][0], t["xy"][1], z])
    if t["mode"] == "leaning":
        n = np.array(t["n"] + [0.0])
        lean = math.radians(LEAN_DEG)
        u = np.array([0.0, 0.0, -math.cos(lean)]) - n * math.sin(lean)
    else:
        u = np.array([0.0, 0.0, -1.0])
    reach = (z - TABLE_Z) / max(0.3, -u[2])                    # gripperframe -> head bottom along u
    away = np.asarray(t["xy"]) - np.array(fixture[:2])
    away = away / (np.linalg.norm(away) or 1.0)
    lift_z = max(z + L + 0.03, CARRY_Z)
    up = motion.cart_path(q0, [gf0[0], gf0[1], lift_z], R)
    if not up or not all(_safe(q) for q in up):
        return None
    side = np.array([-away[1], away[0]])
    offsets = [(s * away, s, 0.04) for s in (0.06, 0.0, 0.10)]
    offsets += [(s * direction, s + 0.15, 0.06) for s in (0.08, 0.12, 0.16)
                for direction in (side, -side, (away + side) / math.sqrt(2), (away - side) / math.sqrt(2))]
    cands = []
    for k in range(16):
        ang = 2 * math.pi * k / 16
        h = np.array([math.cos(ang), math.sin(ang), 0.0])
        d = h * math.cos(LAY_ELEV) + np.array([0.0, 0.0, math.sin(LAY_ELEV)])
        Rr = _rot_between(u, d)
        R_lay = Rr @ R
        points = _GRIPPER_PTS @ R_lay.T
        gz = max(TABLE_Z + 0.5 * b["af"] + 0.012 - (d * reach)[2],
                 TABLE_Z + 0.012 - points[:, 2].min())
        low_points = points[points[:, 2] + gz < BLOCK_TOP_Z + PAD_CLEAR, :2]
        for offset, cost, bolt_clear in offsets:
            dest = gf0[:2] + offset
            head_xy = dest + (d * reach)[:2]
            land = head_xy - h[:2] * 0.5 * L                    # it pivots on the head and falls back along -h
            ends = (head_xy, head_xy - h[:2] * L)
            if not (VIEW_X[0] <= land[0] <= VIEW_X[1] and VIEW_Y[0] <= land[1] <= VIEW_Y[1]):
                continue
            if min(fixture_gap(fixture, e) for e in ends) < bolt_clear:
                continue
            if any(math.dist(land, xy) < 0.10 for xy in stationary):
                continue
            if any(fixture_gap(fixture, pt) < PAD_CLEAR for pt in low_points + dest):
                continue
            score = math.acos(max(-1.0, min(1.0, float(u @ d)))) - 0.5 * float(h[:2] @ away) + 2.0 * cost
            cands.append((score, R_lay, dest, gz, land, h))
            break
    for score, R_lay, dest, gz, land, h in sorted(cands, key=lambda c: c[0])[:6]:
        tilt = pose_path(up[-1], [dest[0], dest[1], max(lift_z, gz + 0.06)], R_lay)
        if tilt is None:
            continue
        down = motion.cart_path(tilt[-1], [dest[0], dest[1], gz], R_lay)
        if not down or not all(_safe(q) for q in down):
            continue
        rise = motion.cart_path(down[-1], [dest[0], dest[1], gz + 0.08], R_lay) or []
        if not all(_safe(q) for q in rise):
            continue
        t["dest"] = land.tolist()
        t["head_dir"] = float(math.atan2(h[1], h[0]))      # it falls with the head this way from the centre
        out = [(q, 0.0) for q in up + tilt + down]
        _hold(out, down[-1], SETTLE_STEPS, 0.0)
        _hold(out, down[-1], OPEN_STEPS, 1.0)
        return out + [(q, 1.0) for q in rise]
    return None
_HALF_FOOT = (0.125, 0.115)


def fixture_gap(fixture, xy) -> float:
    """Distance from a base-frame xy point to the fixture's footprint rectangle (0 inside)."""
    fx, fy, fyaw = fixture
    c, s_ = math.cos(fyaw), math.sin(fyaw)
    dx, dy = xy[0] - fx, xy[1] - fy
    lx, ly = c * dx + s_ * dy, -s_ * dx + c * dy
    return math.hypot(max(abs(lx) - _HALF_FOOT[0], 0.0), max(abs(ly) - _HALF_FOOT[1], 0.0))


def orient_by(det: dict, head_dir: float) -> dict:
    """Make a detection's head end the one toward head_dir (known from how we laid the bolt down)."""
    d = dict(det)
    if abs(_wrap(d["head_yaw"] - head_dir)) > math.pi / 2:
        d["head_yaw"] = _wrap(d["head_yaw"] + math.pi)
        if "head_end" in d and "tail_end" in d:
            d["head_end"], d["tail_end"] = d["tail_end"], d["head_end"]
    return d


class HoleRun:
    """One bolt -> bore goal. States: look (close-up) -> grasp -> check (head / shank / nothing, probes) -> insert."""

    def __init__(self, policy, goal: dict, trust_seat: bool = True):
        self.p = policy
        self.det = dict(goal["part"])
        self.stand_in_tray = goal.get("seat") == "tray" and goal.get("pose") == "standing"
        self.seat = bore_for(self.det) if self.stand_in_tray else goal.get("seat") or bore_for(self.det)
        self.bore = self.seat                                     # the bolt's size: expected to match, checked by grip
        self.trust_seat = trust_seat
        # a smaller bolt may go into a larger bore only when the goal names that bore or the goal picture shows it
        # filled; a seat inferred from the bolt's own size (or none) never takes another size (a decoy?)
        self.swap_ok = goal.get("seat_from") in ("text", "evidence")
        # retries of the same goal (goal["attempt"] = 0, 1, 2, ...) each change the approach; 0 is the default.
        # 1: the other end as the head first (the detected end if that closes on nothing). 2: always trust the close-up, grasp 4 mm
        # higher, insert at half speed. Further attempts alternate 1 and 2. Size / decoy checks are the same.
        a = int(goal.get("attempt", 0) or 0)
        if goal.get("washer_bore_xy") is not None and a > 0:
            a -= 1          # the preceding washer placement on this bore is not a failed bolt attempt
        self.variant = 0 if a <= 0 else (1 if a % 2 == 1 else 2)
        self.flip_once = self.variant == 1
        self.refine_bore = goal.get("refine_bore", False)
        self.reacquire = goal.get("reacquire", False)
        self.stationary = goal.get("stationary", ())
        self.known_nuts = goal.get("known_nuts", ())
        self.rejected: list = []
        self.refined_bore = None
        self.washer_bore_xy = goal.get("washer_bore_xy")
        self.through_washer = goal.get("on") == "washer"
        self.state = "start"
        self.info = None
        self.look_q = None

    def say(self, msg):
        self.p._say(f"hole skill: {msg}")

    def _tries(self) -> int:
        k = getattr(self.p, "_hole_tries", None)
        return k[1] if k and k[0] == self.p.episode else 0

    def _count_try(self):
        self.p._hole_tries = (self.p.episode, self._tries() + 1)

    def push(self, path):
        for q, g in path:
            self.p.queue.append((np.asarray(q, float), g))
        if path:
            self.p.gripper = path[-1][1]

    def _back_to_survey(self, why: str):
        from . import perception
        self.say(why)
        self.p._push(motion.joint_path(self.p._last_q(), perception.SURVEY_Q), 1.0); self.p._hold(6, 1.0)
        self.p.phase = "survey" if self._tries() < MAX_TRIES else "done"
        self.p.skill = None

    def _finish(self):
        """Bolt released over its bore: count it and go back to the survey for the next goal (if the policy plans
        several), else done."""
        if hasattr(self.p, "placed"):
            if getattr(self.p, "goal", None) is not None:
                self.p.goal = {**self.p.goal, "seat": self.info.get("seat", self.seat)}
            self.p.placed += 1
        self.p.phase = "survey" if getattr(self.p, "n_goals", None) else "done"
        self.p.skill = None

    def start(self, obs, joints) -> bool:
        if self._tries() >= MAX_TRIES:
            self.say("out of tries"); self.p.phase = "done"; self.p.skill = None; return True
        self.p.phase = "skill"; self.p.skill = self
        laid = self._laid()
        if laid < MAX_LAYDOWNS:
            gap = fixture_gap(self.p.fixture, self.det["xy"])
            leaning = gap < NEAR_FIXTURE + (0.02 if self.stand_in_tray else 0.0)
            upright = self.det
            b = BOLTS[self.bore]
            if not leaning and "uv" in upright and upright["length"] > 1.25 * (b["length"] + b["head"]):
                # A vertical silhouette projected onto the table can appear longer than the bolt.
                z_mid = TABLE_Z + (b["length"] + b["head"]) / 2
                xy = geom.to_plane(geom.wrist_camera(joints), geom.focal("wrist"),
                                   np.asarray([upright["uv"]]), z_mid)[0, :2]
                upright = {**upright, "xy": xy}
            plan = plan_upright_grasp(self.p._last_q(), upright, self.bore, self.p.fixture, leaning=leaning)
            if plan is not None:
                path, self.tall = plan
                self.say(f"bolt {gap * 1000:.0f} mm from the fixture: checking for a {self.tall['mode']} bolt "
                         f"(pads closed {self.tall['h_tip'] * 1000:.0f} mm up)")
                self.push(path)
                self.state = "tallcheck"
                return True
        self._begin_look()
        return True

    def step(self, obs, joints, grip):
        getattr(self, "_" + self.state)(obs, joints, grip)

    def on_refused(self):
        """The policy's safety layer refused one of our steps (the policy has queued the way back to the survey
        pose): count a try and re-find the bolt from there (here if we moved it, else via the planner)."""
        self._count_try()
        if self._tries() >= MAX_TRIES:
            self.p.phase = "done"; self.p.skill = None; return
        if getattr(self, "lay_xy", None) is not None:
            self.lay_xy = np.asarray(self.det["xy"], float)
            self.state = "resurvey"; return
        self.p.phase = "survey"; self.p.skill = None

    def _laid(self) -> int:
        k = getattr(self.p, "_hole_laid", None)
        return k[1] if k and k[0] == self.p.episode else 0

    def _begin_look(self):
        look = inspect_path(self.p._last_q(), self.det["xy"], allow_rotate=True)
        if look is None:
            self._grasp(self.det); return
        self.push([(q, 1.0) for q in look]); self.p._hold(4, 1.0)
        self.look_q = look[-1]
        self.state = "look"

    def _tallcheck(self, obs, joints, grip):
        """Closed high above the table: anything in the pads is an upright (standing / leaning) bolt."""
        t = self.tall
        if grip <= EMPTY_GRIP or grip > 0.9:
            self.say(f"nothing {t['h_tip'] * 1000:.0f} mm up (gripper {grip:.3f}): the bolt lies")
            self.push([(q, 1.0) for q in plan_open_rise(self.p._last_q(), t)])
            self._begin_look(); return
        self.say(f"holding an upright bolt (gripper {grip:.3f}, {t['mode']}): laying it down")
        lay = plan_lay_down(self.p._last_q(), t, self.bore, self.p.fixture, (*self.stationary, *self.known_nuts))
        self.p._hole_laid = (self.p.episode, self._laid() + 1)
        if lay is None:
            self.push([(q, 1.0) for q in plan_open_rise(self.p._last_q(), t)])
            self._back_to_survey("no lay-down plan; looking again"); return
        self.push(lay)
        self.lay_xy = np.asarray(t.get("dest", t["xy"]), float)
        self.head_dir = t.get("head_dir")
        look = inspect_path(self.p._last_q(), self.lay_xy)
        if look is not None:            # look where it should have landed, close up
            self.push([(q, 1.0) for q in look]); self.p._hold(4, 1.0)
            self.look_q = look[-1]
            self.state = "laylook"
            return
        from . import perception
        self.p._push(motion.joint_path(self.p._last_q(), perception.SURVEY_Q), 1.0); self.p._hold(6, 1.0)
        self.state = "resurvey"

    def _laylook(self, obs, joints, grip):
        """Close-up at the predicted landing spot of a laid-down bolt; the survey pose is the fallback."""
        from . import perception
        if np.abs(joints - self.look_q).max() > 0.01:
            self.p._hold(3); return
        rgb = _rgb(obs)
        dets = perception.detect_parts(rgb, joints, local=True)
        near = self._lay_candidates(dets, 0.10)
        if not near:
            self.say(f"laid bolt not in the close-up at {np.round(self.lay_xy, 3).tolist()}; trying the survey")
            self.p._push(motion.joint_path(self.p._last_q(), perception.SURVEY_Q), 1.0); self.p._hold(6, 1.0)
            self.state = "resurvey"; return
        t = dict(min(near, key=lambda d: math.dist(d["xy"], self.lay_xy)))
        b = BOLTS[self.bore]
        if not self.reacquire and t["length"] < 0.7 * (b["length"] + b["head"]):
            soft = self._lay_candidates(perception.detect_parts(rgb, joints, local=True, local_contrast=20), 0.10)
            credible = [d for d in soft if 0.045 < d["length"] < 0.145 and 0.012 < d["width"] < 0.058
                        and d["length"] > 1.5 * d["width"] and d["length"] > t["length"] * 1.25 and not d["cut"]]
            if len(credible) == 1:
                near = credible
                t = dict(credible[0])
        if getattr(self, "head_dir", None) is not None:
            t = orient_by(t, self.head_dir)
        self.say(f"laid bolt found close up at {[round(v, 3) for v in t['xy']]} (len {t['length']:.3f}, "
                 f"head {math.degrees(t['head_yaw']):.0f} deg)")
        if len(near) == 1:
            self._refine_bore(t)
        self.det = t
        self._grasp(t)

    def _resurvey(self, obs, joints, grip):
        """Back at the survey pose after laying the bolt down: find it near where it was let go (the planner's
        goal-picture matching does not know it moved) and carry on with the lying-bolt grasp."""
        from . import perception
        if np.abs(joints - np.asarray(perception.SURVEY_Q)).max() > 0.01:
            self.p._hold(3); return
        dets = perception.detect_parts(_rgb(obs), joints)
        near = self._lay_candidates(dets, 0.12)
        widened = False
        if not near:
            near = self._lay_candidates(dets, 0.32)
            widened = bool(near)
        if not near:
            self._back_to_survey(f"laid bolt not found near {np.round(self.lay_xy, 3).tolist()}; surveying again"); return
        self.det = dict(min(near, key=lambda d: math.dist(d["xy"], self.lay_xy)))
        self.say(f"laid bolt found at {[round(v, 3) for v in self.det['xy']]} (len {self.det['length']:.3f})")
        if widened and self._laid() < MAX_LAYDOWNS:
            gap = fixture_gap(self.p.fixture, self.det["xy"])
            leaning = gap < NEAR_FIXTURE + (0.02 if self.stand_in_tray else 0.0)
            plan = plan_upright_grasp(self.p._last_q(), self.det, self.bore, self.p.fixture, leaning=leaning)
            if plan is not None:
                path, self.tall = plan
                self.say(f"bolt moved {math.dist(self.det['xy'], self.lay_xy) * 1000:.0f} mm from landing: "
                         f"re-checking for a {self.tall['mode']} bolt")
                self.push(path)
                self.state = "tallcheck"
                return
        self._begin_look()

    def _lay_candidates(self, dets, radius):
        near = [d for d in dets if d["hole"] < 0.05 and d["length"] > 0.022
                and fixture_gap(self.p.fixture, d["xy"]) > 0.01 and math.dist(d["xy"], self.lay_xy) < radius]
        near = [d for d in near if not any(math.dist(d["xy"], xy) < 0.045 for xy in (*self.known_nuts, *self.rejected))
                and all(math.dist(d["xy"], xy) > 0.065 for xy in self.stationary)
                and not (0.035 < d["length"] < 0.080 and 0.024 < d["width"] and d["length"] < 2.05 * d["width"])]
        if not self.reacquire:
            return [d for d in near if d["length"] > 0.035]
        clear = near
        b = BOLTS[self.bore]
        max_len = (b["length"] + b["head"]) * 1.30
        max_w = b["af"] + 0.011
        strong = [d for d in clear if 0.035 < d["length"] < max_len and d["width"] < max_w]
        if strong:
            return strong if len(strong) == 1 else []
        # The release moved this part away from the original evidence. Only relax the silhouette
        # for a unique detection next to the predicted landing point. Insertion still checks the head.
        weak = [d for d in clear if d["length"] <= 0.035 and d["length"] >= 1.3 * d["width"]
                and math.dist(d["xy"], self.lay_xy) < 0.05]
        return weak if len(weak) == 1 else []

    def _look_candidate(self, det):
        return True

    def _look(self, obs, joints, grip):
        from . import perception
        if not perception.view_settled(joints, self.look_q, self.reacquire):
            self.p._hold(3); return
        t0 = self.det
        rgb = _rgb(obs)
        dets = perception.detect_parts(rgb, joints, local=True)
        near = [d for d in dets if math.dist(d["xy"], t0["xy"]) < 0.05 and d["length"] > 0.02 and self._look_candidate(d)
                and all(math.dist(d["xy"], xy) > 0.065 for xy in self.stationary)]
        t = dict(max(near, key=lambda d: d["pixels"])) if near else dict(t0)
        if self.reacquire and max(t["length"], t0["length"]) < 0.04:
            soft = perception.detect_parts(rgb, joints, local=True, local_contrast=20)
            credible = [d for d in soft if math.dist(d["xy"], t0["xy"]) < 0.032 and 0.045 < d["length"] < 0.075
                        and 0.012 < d["width"] < 0.032 and d["hole"] < 0.05 and not d["cut"]
                        and all(math.dist(d["xy"], xy) > 0.065 for xy in self.stationary)]
            if len(credible) == 1:
                near = credible
                t = dict(credible[0])
        elif not self.reacquire and (not near or max(t["length"], t0["length"]) < 0.055):
            soft = perception.detect_parts(rgb, joints, local=True, local_contrast=20)
            min_gain = max(t["length"], t0["length"]) * 1.25
            credible = [d for d in soft if math.dist(d["xy"], t0["xy"]) < 0.07 and 0.045 < d["length"] < 0.145
                        and 0.012 < d["width"] < 0.058 and d["length"] > 1.5 * d["width"]
                        and d["length"] > min_gain and d["hole"] < 0.05 and not d["cut"]
                        and all(math.dist(d["xy"], xy) > 0.065 for xy in self.stationary)]
            if len(credible) == 1:
                near = credible
                t = dict(credible[0])
        why = "found" if near else "missed"
        b = BOLTS[self.bore]
        length = b["length"] + b["head"]
        if (self.trust_seat and not self.stand_in_tray and getattr(self, "head_dir", None) is None
                and t["length"] < 0.55 * length and fixture_gap(self.p.fixture, t0["xy"]) > NEAR_FIXTURE):
            for local, lc in ((False, 20), (True, 20), (True, 12)):
                bright = perception.detect_parts(rgb, joints, plane_dz=0.7 * b["af"], local=local, local_contrast=lc)
                whole = [d for d in bright if math.dist(d["xy"], t0["xy"]) < 0.075
                         and 0.8 * length < d["length"] < 1.35 * length
                         and 0.55 * b["af"] < d["width"] < 1.3 * b["af"]
                         and d["length"] > 2.2 * d["width"] and d["hole"] < 0.05 and not d["cut"]
                         and all(math.dist(d["xy"], xy) > 0.065 for xy in self.stationary)]
                if len(whole) == 1:
                    near, t, why = whole, dict(whole[0]), "recovered full silhouette"
                    break
        # the arm's shadow falls on the close-up more than on the survey: when the two disagree on the axis, keep
        # the look that saw more of the bolt (the close-up only if clearly longer)
        if (why == "found" and self.variant != 2 and _axis_diff(t["axis_yaw"], t0["axis_yaw"]) > AXIS_AGREE
                and t["length"] < 1.1 * t0["length"]):
            t, why = dict(t0), "disagreed with the survey on the axis; using the survey"
        # shadows and the finger mask only ever cut a footprint short: the longer look is nearer the truth
        t["length"] = max(t["length"], t0.get("length", 0.0))
        self.say(f"close-up {why}: {[round(v, 3) for v in t['xy']]} len {t['length']:.3f} "
                 f"head {math.degrees(t['head_yaw']):.0f} deg (survey {math.degrees(t0['head_yaw']):.0f})")
        if getattr(self, "head_dir", None) is not None:      # we laid it down: we know which end is the head
            t = orient_by(t, self.head_dir)
        if not self.trust_seat:
            self.bore = self.seat = bore_for(t)
        elif len(near) == 1 and why == "found":
            self._refine_bore(near[0])
        self.det = t
        self._grasp(t)

    def _refine_bore(self, det):
        if not self.refine_bore or det["hole"] >= 0.08 or det["length"] <= 1.5 * det["width"]:
            return
        measured = bore_for(det)
        if BOLTS[measured]["af"] <= BOLTS[self.bore]["af"]:
            return
        if any(g["seat"] == measured for g in getattr(self.p, "done_goals", ())):
            return
        self.bore = self.refined_bore = measured
        self.say(f"close-up measured {measured}; waiting for grip confirmation")

    def _grasp(self, det, head_flip: bool = False):
        if self.flip_once and getattr(self, "head_dir", None) is None:   # retry 1: the other end is the head
            head_flip = not head_flip
        self.flip_once = False
        g = plan_grasp(self.p._last_q(), det, self.bore, head_flip=head_flip,
                       z_off=0.004 if self.variant == 2 else 0.0)
        self.say(f"bolt {[round(v, 3) for v in det['xy']]} -> {self.bore}; head {math.degrees(det['head_yaw']):.0f} deg"
                 f"; grasp plan {'ok' if g else 'FAILED'}")
        if g is None:
            self._back_to_survey("no grasp plan"); self._count_try(); return
        path, self.info = g
        self._count_try()
        self.push(path)
        self.state = "check"

    def _release_and_survey(self, why, wrong_part: bool = False):
        self.push(plan_release(self.p._last_q(), self.info))
        if (self.reacquire or getattr(self, "lay_xy", None) is not None) and self._tries() < MAX_TRIES:
            # we moved this bolt: the planner's goal-picture matching would not find it again
            from . import perception
            self.say(why + " (re-finding the moved bolt here)")
            if wrong_part and getattr(self, "lay_xy", None) is not None:
                self.rejected.append(tuple(self.det["xy"]))
            else:
                self.lay_xy = np.asarray(self.det["xy"], float)
            self.p._push(motion.joint_path(self.p._last_q(), perception.SURVEY_Q), 1.0); self.p._hold(6, 1.0)
            self.state = "resurvey"
            return
        self._back_to_survey(why)

    def _check(self, obs, joints, grip):
        info = self.info
        w = grip_width(grip)
        c = classify_grip(grip, info["bore"])
        self.say(f"gripper {grip:.3f} (~{w * 1000:.0f} mm) after closing: "
                 f"{'nothing' if c is None else ('M' + c[0][-2:] + (' head' if c[1] else ' shank'))}, probes {info['probes']}")
        if self.refined_bore and abs(grip - _HEAD_GRIP[self.refined_bore]) > 0.025 and (c is None or c[1]):
            self._release_and_survey("grip does not confirm the close-up size"); return
        allowed = "bore_m30" if (self.swap_ok or not self.trust_seat or self.stand_in_tray) else (self.refined_bore or self.seat)
        widest = BOLTS[allowed]["af"]
        if w > widest + WIDE_SLACK and grip <= 0.9:
            self._release_and_survey("closed wider than the head: not across the bolt; looking again"); return
        if c is not None and not c[1]:                      # on a shank: that size; probe toward the head
            set_bolt(info, c[0])
            if info["probes"] < max(MAX_PROBES, math.ceil(BOLTS[c[0]]["length"] / PROBE_STEP)):
                probe = plan_probe(self.p._last_q(), info)
                if probe is not None:
                    self.say("closed on the shank; probing toward the head")
                    self.push(probe); return
        if c is None and info["probes"] > 0 and grip <= 0.9:
            # shank, then nothing one probe further: the shank ends there, so that end is the tip
            tip = tip_from_probes(info)
            hd = _wrap(info["head_yaw"] + math.pi)
            det = det_from_tip(tip, hd, info["bore"], self.det)
            self.push(plan_release(self.p._last_q(), info))
            self.say(f"the shank ends at {np.round(tip, 3).tolist()}: the head is the other way; re-grasping there")
            self.det = det
            if self._tries() < MAX_TRIES + 1:
                self._grasp(det); return
        if c is None and info["probes"] == 0 and grip <= 0.9 and info.get("inward", 0) < MAX_INWARD_PROBES:
            probe = plan_probe(self.p._last_q(), info, step=-INWARD_STEP, count_probe=False)
            if probe is not None:
                self.say(f"closed on nothing at head end; probing inward ({info.get('inward', 0)}/{MAX_INWARD_PROBES})")
                self.push(probe); return
        if c is None and info["probes"] == 0 and self.variant == 1 and not getattr(self, "unflipped", False):
            # retry 1 tried the other end first and closed on nothing there: grasp the detected head end now
            self.unflipped = True
            self.push(plan_release(self.p._last_q(), info))
            self.say("nothing at the other end; grasping the detected head end")
            self._grasp(self.det); return
        if c is None or not c[1]:
            self._release_and_survey("no head in the grip; looking again"); return
        if info.get("inward", 0) > 0 and not info.get("centered"):
            # first contact after stepping inward from nothing catches the head's outer edge: center the pads on it
            probe = plan_probe(self.p._last_q(), info, step=-0.010, count_probe=False)
            if probe is not None:
                info["centered"] = True
                self.say("centering grip on head after inward probe")
                self.push(probe); return
        if self.refined_bore:
            if c[0] != self.refined_bore:
                self._release_and_survey("grip does not confirm the close-up size"); return
            self.seat = self.refined_bore
        bolt = c[0]
        set_bolt(info, bolt)
        self.bore = bolt
        seat = self.seat
        if self.stand_in_tray:
            regrasp = plan_tray_regrasp(self.p._last_q(), info, self.p.fixture, self.stationary)
            if regrasp is None:
                self._release_and_survey("no safe tray regrasp"); return
            path, self.info = regrasp
            self.push(path)
            self.state = "tray_grasp"
            return
        if bolt != seat:
            if not self.trust_seat:                          # our own hook: the bore follows the bolt
                seat = self.seat = bolt
                self.say(f"an M{bolt[-2:]} head: going to {seat}")
            elif SIZE_ORDER.index(bolt) > SIZE_ORDER.index(seat):
                self._release_and_survey(f"an M{bolt[-2:]} head is too big for {seat}; looking again", wrong_part=True); return
            elif not (self.swap_ok and fits(bolt, seat)):
                why = "the goal seat only follows the bolt's size" if not self.swap_ok else "it does not stand in it"
                self._release_and_survey(f"an M{bolt[-2:]} bolt, not for {seat} ({why}); looking again", wrong_part=True); return
            else:
                self.say(f"an M{bolt[-2:]} bolt into {seat} (the goal's seat; a smaller bolt stands in it)")
        info["seat"] = seat
        if self.washer_bore_xy is not None:
            info["washer_bore_xy"] = self.washer_bore_xy
        insert_step = INSERT_STEP / 2 if self.variant == 2 else INSERT_STEP
        ins = plan_insert(self.p._last_q(), info, self.p.fixture, insert_step=insert_step)
        if ins is None and "washer_bore_xy" in info:
            info.pop("washer_bore_xy")
            ins = plan_insert(self.p._last_q(), info, self.p.fixture, insert_step=insert_step)
        if ins is None:
            self._release_and_survey("insert plan failed"); return
        from . import perception
        self.push(ins)
        q_end = self.p._last_q()
        retreat = (self.p._retreat_path(q_end) if self.through_washer
                   else motion.joint_path(q_end, perception.SURVEY_Q))
        if retreat is not None:
            self.p._push(retreat, 1.0)
        self.p._hold(6, 1.0)
        self.state = "done"

    def _tray_grasp(self, obs, joints, grip):
        info = self.info
        b = BOLTS[info["bore"]]
        if grip > 0.9 or abs(grip_width(grip) - b["d"]) > 0.004:
            self._release_and_survey("tray regrasp did not catch the shank"); return
        path = plan_stand_in_tray(self.p._last_q(), info, self.p.fixture, self.p._tray_xy())
        if path is None:
            self._release_and_survey("no safe head-down tray plan"); return
        self.push(path)
        info["seat"] = "tray"
        self.state = "done"

    def _done(self, obs, joints, grip):
        self.say(f"M{self.info['bore'][-2:]} bolt released over {self.info.get('seat', self.info['bore'])}")
        self._finish()


def run(policy, goal: dict, obs, joints, trust_seat: bool = True) -> bool:
    """SEAT_SKILLS entry for bore_m16 / bore_m24 / bore_m30. goal = {part: survey detection, seat, kind, size,
    seat_from ("text" / "evidence" / "size": a smaller bolt only for the first two), attempt (0, 1, 2...: retries
    of the same goal take a different approach)}.
    Queues motion on `policy` and sets policy.phase = "skill" (policy.skill = the runner). Returns False, touching
    nothing, when it declines (a bolt against the fixture: leaning on its head, not lying) - fall back then."""
    return HoleRun(policy, goal, trust_seat).start(obs, joints)


MIN_FRAGMENT = 0.015      # a visible piece of the bolt this long can be it (the fixture can hide the rest)
NUT_RATIO = 1.35          # length / width below this (and >= 30 mm long): a nut / washer face, never the bolt


def bolt_like(d: dict, bolt: str) -> bool:
    """Could this detection be (a visible piece of) a lying `bolt`? Not a ring, not a nut-shaped blob, not wider
    than the bolt's head seen at a slant."""
    if d["hole"] >= 0.05 or d["length"] < MIN_FRAGMENT:
        return False
    ratio = d["length"] / max(d["width"], 1e-3)
    if ratio < NUT_RATIO and d["length"] >= 0.03:
        return False
    return d["width"] <= 1.5 * BOLTS[bolt]["af"] + 0.010


# ===================================================================== a bolt standing on its head in the tray
HEAVY_TRAY_CARRY_STEP = 0.012
TRAY_FLOOR_Z = -0.183      # tray floor (base frame)
STAND_FROM_TIP = 0.018     # grasp the shank this far from the tip: the whole bolt hangs below the pads, head down
STAND_DROP = 0.02          # head this far above the tray floor at release (it drops onto its head and stands)
# approach headings from the fixture's +x (gripper body back over the tray's open side, never over the block)
STAND_DPSI = (0, 30, -30, 60, -60, 90, -90, 15, -15, 45, -45, 75, -75, 105, -105, 120, -120)


def tray_xy(fixture) -> np.ndarray:
    fx, fy, fyaw = fixture
    lx, ly = geom.G()["seats_in_fixture_frame"]["tray"]["local_xy"]
    c, s_ = math.cos(fyaw), math.sin(fyaw)
    return np.array([fx + c * lx - s_ * ly, fy + s_ * lx + c * ly])


TRAY_RIM_Z = -0.165        # tray wall top; the fixture block is far higher but the arm never goes over it here
WRIST_R = 0.055            # UR wrist link radius about its joint origins
BODY_R = 0.05              # gripper body radius about its axis
STAND_FINGER_Y = 0.06      # finger reach either side when released partly open (STAND_OPEN)
STAND_OPEN = 0.55          # gripper command at the tray release: wide enough for a shank, fingers clear the block
TRAY_INNER_X0 = -0.121     # tray inner front wall, fixture x (m); the block face is at -0.026
STAND_LY = (0.0, -0.04, 0.04, -0.06, 0.06, -0.08, 0.08)   # spots along the tray's long side (fixture y), centre first


def _stand_deficit(q, fixture) -> float:
    """How far (m) the arm at q dips below what it must clear when the gripper lies horizontal over the tray: the
    wrist links and the gripper body, each over the fixture footprint (tray rim) or the open table, + 1 cm."""
    o = joint_origins(q)
    T = geom.gripperframe(q)
    body = [T[:3, 3] + T[:3, :3] @ np.array([x, y, z]) for z in (-0.13, -0.06, 0.0)
            for x in (-BODY_R, BODY_R) for y in (-BODY_R, BODY_R)]
    fingers = [T[:3, 3] + T[:3, :3] @ np.array([x, y, z]) for z in (0.09, 0.135)
               for x in (-0.02, 0.02) for y in (-STAND_FINGER_Y, STAND_FINGER_Y)]
    pts = [(o[k], WRIST_R) for k in (3, 4, 5)] + [(p, 0.0) for p in body + fingers]
    fx, fy, fyaw = fixture
    c, s_ = math.cos(fyaw), math.sin(fyaw)
    worst = 0.0
    for p, r in pts:
        dx, dy = p[0] - fx, p[1] - fy
        lx, ly = c * dx + s_ * dy, -s_ * dx + c * dy               # fixture frame
        m = r + 0.01
        if -0.026 - m <= lx <= 0.125 + m and abs(ly) <= 0.115 + m:
            floor = BLOCK_TOP_Z                                     # the raised block (holes, pockets)
        elif abs(lx) <= 0.125 + m and abs(ly) <= 0.115 + m:
            floor = TRAY_RIM_Z                                      # the tray and its walls
        else:
            floor = TABLE_Z
        worst = max(worst, floor + 0.01 - (p[2] - r))
    return worst


def plan_tray_stand(q0, info: dict, fixture, avoid=()):
    """Holding a bolt by the shank near its tip (just grasped, gripper top-down): lift, turn the gripper horizontal
    with the head DOWN (the bolt hangs below the pads), lower it over the tray centre and let go with the head
    STAND_DROP above the floor - or higher when the wrist / gripper body (level with the grasp, behind it) would
    otherwise reach the tray rim or the table (short bolts: M16, M24). The approach heading with the lowest
    release is used. Waypoints or None."""
    b = BOLTS[info["bore"]]
    L = b["length"] + b["head"]
    # stand it near the tray's front wall (head corner + 8 mm off it), as far from the block face as it goes:
    # the gripper lies horizontal beside the bolt and must not reach the block
    fx, fy, fyaw = fixture
    lx0 = TRAY_INNER_X0 + b["af"] / math.sqrt(3.0) + 0.008
    c_, s_ = math.cos(fyaw), math.sin(fyaw)
    # along the tray's long side; front row first (away from the block), then 1.5 cm further in
    spots = [(fx + c_ * lx - s_ * ly, fy + s_ * lx + c_ * ly) for lx in (lx0, lx0 + 0.015) for ly in STAND_LY]
    clear = b["af"] / math.sqrt(3.0) + 0.030      # from parts already in the tray (a nut placed first, ...)
    spots = [p for p in spots if all(math.dist(p, a) > clear for a in avoid)] or spots
    d = info["d"]
    below = L - (info.get("at_tip") or STAND_FROM_TIP)              # grasp point above the head bottom
    z_rel0 = TRAY_FLOOR_Z + STAND_DROP + below      # the tip is found to ~1 cm: never push the head on the floor
    q = np.asarray(q0, float)
    T = geom.gripperframe(q)
    z_lift = max(CARRY_Z, z_rel0 + 0.12)
    up = motion.cart_path(q, list(T[:2, 3]) + [z_lift], T[:3, :3])
    if up is None or not all(_safe(p) for p in up):
        return None
    q = up[-1] if up else q
    sig = info["sigma"]
    cands = []
    for k, (cx, cy) in enumerate(spots):
        for dpsi in STAND_DPSI:
            psi = fixture[2] + math.radians(dpsi)
            a = np.array([math.cos(psi), math.sin(psi), 0.0])
            x = np.array([0.0, 0.0, sig])
            R_up = np.column_stack([x, np.cross(a, x), a]) @ _ry(-sig * _lying_tilt(info["bore"]))
            R = _exp(a * math.pi) @ R_up                            # head down, same approach
            P = (lambda R_, cx_, cy_: (lambda z: np.array([cx_, cy_, z]) - d * R_[:, 2]))(R, cx, cy)
            qr = ik.solve(P(z_rel0), R, q, iters=200)
            if qr is None or not _safe(qr):
                continue
            lift = _stand_deficit(qr, fixture)
            if lift > 0.06:                                         # a drop beyond ~8 cm would not stand
                continue
            cands.append((lift + 0.001 * k, dpsi, R, P))
    for lift0, dpsi, R, P in sorted(cands, key=lambda c: c[0])[:8]:
        for qh in _final_qs(q, P(max(CARRY_Z, z_rel0 + lift0 + 0.06)), R):
            # the arm's configuration (wrist height) depends on the IK branch: re-measure on the real release pose
            lift, chain = lift0, None
            for _ in range(3):
                z_rel = z_rel0 + lift
                z_pre = z_rel + 0.04
                z_high = max(CARRY_Z, z_pre + 0.02)
                chain = _chain(q, qh, P, R, z_high, z_pre, z_rel,
                               carry_step=HEAVY_TRAY_CARRY_STEP if info["bore"] == "bore_m30" else motion.MAX_JOINT_STEP)
                if chain is None:
                    break
                more = _stand_deficit((chain[2] or chain[1] or chain[0])[-1], fixture)
                if more <= 0.002:
                    break
                lift += more + 0.003
                chain = None
            if chain is None or lift > 0.07:
                continue
            carry, down, ins, ret = chain
            qr = (ins or down or carry)[-1]
            info["dpsi"], info["stand_drop"] = dpsi, STAND_DROP + lift
            out = [(p, 0.0) for p in up + carry + down + ins]
            _hold(out, qr, SETTLE_STEPS, 0.0)
            _hold(out, qr, OPEN_STEPS + 4, STAND_OPEN)
            return out + [(p, STAND_OPEN) for p in ret]
    return None


class TrayStandRun(HoleRun):
    """A bolt -> standing on its head in the tray. Same look / upright handling as the hole skill; the grasp is on
    the shank near the tip (probed toward the tip until the end is found), the placement plan_tray_stand."""

    def start(self, obs, joints) -> bool:
        from . import perception
        try:                                  # the survey view: parts already in the tray, to stand clear of
            fx, fy, fyaw = self.p.fixture
            c_, s_ = math.cos(fyaw), math.sin(fyaw)
            self.tray_avoid = []
            for d in perception.detect_parts(_rgb(obs), joints):
                dx, dy = d["xy"][0] - fx, d["xy"][1] - fy
                lx, ly = c_ * dx + s_ * dy, -s_ * dx + c_ * dy
                if TRAY_INNER_X0 - 0.01 < lx < -0.02 and abs(ly) < 0.12 and math.dist(d["xy"], self.det["xy"]) > 0.03:
                    self.tray_avoid.append(tuple(d["xy"]))
            # the policy's own tray slots for the parts it placed before (tray centre -+4 cm along the tray)
            placed = getattr(self.p, "tray_placed", None)
            if placed:
                self.tray_avoid += [tuple(xy) for xy in placed]
            elif (getattr(self.p, "n_goals", None) or 1) > 1:
                tx, ty = tray_xy(self.p.fixture)
                for k in range(getattr(self.p, "placed", 0) or 0):
                    dy = -0.04 if k % 2 == 0 else 0.04
                    self.tray_avoid.append((tx - s_ * dy, ty + c_ * dy))
            if self.tray_avoid:
                self.say(f"already in the tray: {[[round(v, 3) for v in a] for a in self.tray_avoid]}")
        except Exception:                     # perception trouble must not stop the skill
            self.tray_avoid = []
        return super().start(obs, joints)

    def __init__(self, policy, goal: dict):
        super().__init__(policy, {**goal, "seat": None}, trust_seat=False)
        size = goal.get("size")
        self.bore = {16: "bore_m16", 24: "bore_m24", 30: "bore_m30"}.get(size, bore_for(self.det))
        self.seat = "tray"
        self.tip_found = False

    def _look(self, obs, joints, grip):
        super()._look(obs, joints, grip)      # ends in self._grasp (our override)
        self.seat = "tray"

    def _look_candidate(self, det):
        return bolt_like(det, self.bore)

    def _refine_bore(self, det):
        if bolt_like(det, bore_for(det)) and det["length"] >= 0.055:
            self.bore = bore_for(det)

    def _grasp(self, det, head_flip: bool = False):
        if self.bore == "tray" or self.bore not in BOLTS:
            self.bore = bore_for(det)
        g = plan_grasp(self.p._last_q(), det, self.bore, head_flip=head_flip,
                       at_tip=STAND_FROM_TIP + (0.0 if self.tip_found else 0.006))
        self.say(f"bolt {[round(v, 3) for v in det['xy']]} -> standing in the tray; head "
                 f"{math.degrees(det['head_yaw']):.0f} deg; tip grasp plan {'ok' if g else 'FAILED'}")
        if g is None:
            self._back_to_survey("no grasp plan"); self._count_try(); return
        path, self.info = g
        self._count_try()
        self.push(path)
        self.state = "check"

    def _check(self, obs, joints, grip):
        info = self.info
        c = classify_grip(grip, info["bore"])
        self.say(f"gripper {grip:.3f} (~{grip_width(grip) * 1000:.0f} mm) at the tip end: "
                 f"{'nothing' if c is None else ('M' + c[0][-2:] + (' head' if c[1] else ' shank'))}, probes {info['probes']}")
        h = np.array([math.cos(info["head_yaw"]), math.sin(info["head_yaw"])])
        if c is not None and c[1]:                     # a head: this is the head end; the tip is the other end
            self.push(plan_release(self.p._last_q(), info))
            if self._tries() < MAX_TRIES + 1:
                # the head is here (we probed toward it): the tip is a bolt length the other way
                b = BOLTS[c[0]]
                # first grasp: the presumed tip end is the head; probing: we moved toward the presumed tip and met
                # the head. Either way the head lies opposite to the presumed head direction.
                toward = _wrap(info["head_yaw"] + math.pi)
                p = np.array([math.cos(toward), math.sin(toward)])
                tip = np.asarray(info["xy"]) - p * (b["length"] + 0.5 * b["head"])
                self.bore = c[0]
                self.det = det_from_tip(tip, toward, c[0], self.det)
                self.tip_found = False
                # we know where the head is: look again close up there for the bolt's real axis
                self.head_at = np.asarray(info["xy"], float)
                look = inspect_path(self.p._last_q(), self.head_at)
                if look is not None:
                    self.say(f"that was the head (at {np.round(self.head_at, 3).tolist()}): looking at it close up")
                    self.push([(q, 1.0) for q in look]); self.p._hold(4, 1.0)
                    self.look_q = look[-1]
                    self.state = "headlook"; return
                self.say(f"that was the head: the tip is about {np.round(tip, 3).tolist()}"); self._grasp(self.det); return
            self._release_and_survey("head where the tip should be; looking again"); return
        if c is not None and not self.tip_found:       # on the shank: probe toward the tip until it ends
            set_bolt(info, c[0]); self.bore = c[0]
            if info["probes"] < math.ceil((BOLTS[c[0]]["length"] + 0.02) / PROBE_STEP):
                tip_dir = {**info, "head_yaw": _wrap(info["head_yaw"] + math.pi)}
                probe = plan_probe(self.p._last_q(), tip_dir)
                if probe is not None:
                    info.update(xy=tip_dir["xy"], probes=tip_dir["probes"])
                    self.say("on the shank; probing toward the tip")
                    self.push(probe); return
        if c is None and info["probes"] > 0 and not self.tip_found:
            # shank, then nothing one probe toward the tip: the tip is behind the empty pads
            tip = np.asarray(info["xy"]) + h * (0.5 * PROBE_STEP + PAD_HALF)
            self.push(plan_release(self.p._last_q(), info))
            det = det_from_tip(tip, info["head_yaw"], info["bore"], self.det)
            self.det, self.tip_found = det, True
            self.say(f"tip at {np.round(tip, 3).tolist()}: grasping {STAND_FROM_TIP * 1000:.0f} mm from it")
            self._grasp(det); return
        if c is None or not self.tip_found:
            self._release_and_survey("no shank in the grip; looking again"); return
        set_bolt(info, c[0]); self.bore = c[0]
        plan = plan_tray_stand(self.p._last_q(), info, self.p.fixture, getattr(self, "tray_avoid", ()))
        if plan is None:
            self._release_and_survey("no tray placement plan"); return
        from . import perception
        self.push(plan)
        self.p._push(motion.joint_path(self.p._last_q(), perception.SURVEY_Q), 1.0); self.p._hold(6, 1.0)
        self.state = "done"

    def _headlook(self, obs, joints, grip):
        """Close-up above the head we just touched: the bolt is the bolt-like blob with an end at the head; its other
        end is the tip."""
        from . import perception
        if np.abs(joints - self.look_q).max() > 0.01:
            self.p._hold(3); return
        best = None
        for d in perception.detect_parts(_rgb(obs), joints, local=True):
            if not bolt_like(d, self.bore) or "head_end" not in d:
                continue
            ends = [np.asarray(d["head_end"]), np.asarray(d["tail_end"])]
            near_end = min(range(2), key=lambda k: np.linalg.norm(ends[k] - self.head_at))
            if np.linalg.norm(ends[near_end] - self.head_at) > 0.035:
                continue
            if best is None or d["length"] > best[0]["length"]:
                best = (d, near_end)
        if best is None:
            self.say("no bolt with an end at the head in the close-up; using the estimate")
            self._grasp(self.det); return
        d, near_end = best
        d = dict(d)
        if near_end == 1:                     # the detector's tail end is where the head is: swap
            d["head_end"], d["tail_end"] = d["tail_end"], d["head_end"]
            d["head_yaw"] = _wrap(d["head_yaw"] + math.pi)
        self.say(f"bolt from the head {np.round(self.head_at, 3).tolist()} along {math.degrees(d['head_yaw'] + math.pi):.0f} deg "
                 f"(len {d['length']:.3f})")
        self.det = d
        self._grasp(d)

    def _done(self, obs, joints, grip):
        self.say(f"M{self.info['bore'][-2:]} bolt released standing in the tray (head {self.info.get('stand_drop', 0) * 1000:.0f} mm "
                 f"above the floor, heading {self.info.get('dpsi')})")
        self._finish()


def run_tray_standing(policy, goal: dict, obs, joints) -> bool:
    """A tray goal with pose "standing" (a bolt on its head in the tray). Queues motion and sets policy.phase =
    "skill" like run(); False (touching nothing) when it declines."""
    return TrayStandRun(policy, goal).start(obs, joints)
