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
    from ..safety import inside as _safe
except ImportError:  # pragma: no cover
    from policy.safety import inside as _safe

TABLE_Z = -0.187
GRASP_Z_M16 = -0.0473      # gripperframe height that grasps a lying M16 (head on a flat, axis 12 mm up)
CARRY_Z = 0.15
GRASP_SETTLE, RELEASE_SETTLE = 5, 6   # still before the head grasp / the release: they set the bolt's position
CLOSE_STEPS, OPEN_STEPS, SETTLE_STEPS = 10, 8, 3   # the gripper closes fully in 8 steps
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
               z_off: float = 0.0):
    """Top-down grasp on the bolt head. Returns (waypoints, info) or None. `info` carries what plan_insert needs."""
    bore = bore or bore_for(det)
    b = BOLTS[bore]
    hd = det["head_yaw"] + (math.pi if head_flip else 0.0)
    h = np.array([math.cos(hd), math.sin(hd)])
    key = "tail_end" if head_flip else "head_end"      # flipped: the head is at the other end of the footprint
    head_end = np.asarray(det[key], float) if key in det else np.asarray(det["xy"], float) + h * 0.5 * det["length"]
    gx, gy = head_end - h * (0.5 * b["head"] + GRASP_IN)
    # fingers across the bolt; of the two symmetric headings take the one with the head along the gripper's +x
    # (sigma = +1): the re-oriented, head-up pose is then reachable for every bore and fixture yaw we tried
    yaws = sorted((hd + math.pi / 2, hd - math.pi / 2), key=lambda v: -float(ik.rot_topdown(v)[:2, 0] @ h))
    if other_heading:          # retry: the other symmetric heading first (sigma -1)
        yaws = yaws[::-1]
    axis_h = 0.5 * b["af"]                                     # head lies on a flat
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
    _hold(path, down[-1], GRASP_SETTLE, 1.0)
    _hold(path, down[-1], CLOSE_STEPS, 0.0)
    # no lift: the caller reads the gripper here (head / shank / nothing) and may probe along the bolt first
    # d: gripperframe -> bolt axis along the approach; grasp_u: grasp point above the bearing face (under the head)
    info = dict(bore=bore, sigma=sigma, d=float(z - (TABLE_Z + axis_h)), grasp_u=0.5 * b["head"] - GRASP_IN,
                head_yaw=hd, xy=(float(gx), float(gy)), z=float(z), R=R, probes=0)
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


def _joint_move_safe(q0, q1):
    path = motion.joint_path(q0, q1)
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
                _hold(out, qr, RELEASE_SETTLE, 0.0)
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
           fixture=None, d: float = 0.0, below: float = 0.0, sigma: float = 1.0):
    """carry (joint move to qh), down to the pre-insert height, slow insert, retreat up; None if any part is unsafe."""
    ok = lambda path: path is not None and all(_safe(p) for p in path)
    carry = _joint_move_safe(q, qh)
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


BORE_LOOK_DIST, BORE_PIXEL = 0.20, (320, 100)   # seat_refine's intended view
MAX_BORE_FIX = 0.008       # m: a measured bore centre further than this from the fixture fit is not trusted
LYING_GAP = 0.09           # look-first only this far from the fixture (nearer may lean)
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
    """_plan_lay_down with room to spare from the fixture; with the tighter spacing when no such spot is reachable."""
    return (_plan_lay_down(q0, t, bore, fixture, stationary, t["mode"] == "leaning")
            or (t["mode"] == "leaning" and _plan_lay_down(q0, t, bore, fixture, stationary, False)) or None)


def _plan_lay_down(q0, t: dict, bore: str, fixture, stationary=(), roomy: bool = False):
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
    cands = []
    for k in range(16):
        ang = 2 * math.pi * k / 16
        h = np.array([math.cos(ang), math.sin(ang), 0.0])
        d = h * math.cos(LAY_ELEV) + np.array([0.0, 0.0, math.sin(LAY_ELEV)])
        Rr = _rot_between(u, d)
        R_lay = Rr @ R
        # A leaning grasp can catch the head instead of the upper shank. Its landing
        # prediction is then short by several cm; leave room for the subsequent head grasp.
        shifts = (0.12, 0.16, 0.10) if roomy else (0.06, 0.0, 0.10)
        for shift in shifts:
            dest = gf0[:2] + away * shift
            head_xy = dest + (d * reach)[:2]
            land = head_xy - h[:2] * 0.5 * L                    # it pivots on the head and falls back along -h
            ends = (head_xy, head_xy - h[:2] * L)
            if not (VIEW_X[0] <= land[0] <= VIEW_X[1] and VIEW_Y[0] <= land[1] <= VIEW_Y[1]):
                continue
            if min(fixture_gap(fixture, e) for e in ends) < (0.06 if roomy else 0.04):
                continue
            if any(math.dist(land, xy) < 0.10 for xy in stationary):
                continue
            # lowest release height: the head bottom and every gripper point clear of the table
            gz = max(TABLE_Z + 0.5 * b["af"] + 0.012 - (d * reach)[2],
                     max(TABLE_Z + 0.012 - (R_lay @ p)[2] for p in _GRIPPER_PTS))
            score = math.acos(max(-1.0, min(1.0, float(u @ d)))) - 0.5 * float(h[:2] @ away) + 2.0 * shift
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


def laid_endpoints(det, joints, bore, plane_dz=.01):
    """Undo height parallax in a laid bolt's head/tip endpoints before choosing a grasp.

    The detector projects both onto one low plane. In the tilted post-lay view,
    the head's top is much higher and its apparent endpoint can be centimetres out.
    """
    if det.get("head_plane_refined") or "head_end" not in det or "tail_end" not in det:
        return det
    b = BOLTS[bore]
    T, f = geom.wrist_camera(joints), geom.focal("wrist")
    points = np.array([[*det[k], TABLE_Z + plane_dz] for k in ("head_end", "tail_end")])
    uv, _ = geom.project(T, f, points)
    head = geom.to_plane(T, f, uv[:1], TABLE_Z + b["af"])[0, :2]
    tail = geom.to_plane(T, f, uv[1:], TABLE_Z + b["d"])[0, :2]
    axis = head - tail
    yaw = float(math.atan2(axis[1], axis[0]))
    return dict(det, head_end=head.tolist(), tail_end=tail.tolist(), xy=((head + tail) / 2).tolist(),
                length=float(np.linalg.norm(axis)), head_yaw=yaw, axis_yaw=yaw, head_plane_refined=True)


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
        self.lay_views = 0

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
        if self._begin_bore_look(joints):
            return True
        return self._start_bolt(joints)

    def _begin_bore_look(self, joints) -> bool:
        """Look at the bore from close by before the pick: its measured centre (about 1 mm) replaces the fixture fit's
        (about 4 mm), which otherwise decides where the bolt ends up. Once per bore and episode."""
        from .skill_pocket import look_target
        known = getattr(self.p, "_bore_seen", None)
        if known is None or known[0] != self.p.episode:
            known = self.p._bore_seen = (self.p.episode, {})
        if self.stand_in_tray or self.through_washer or self.washer_bore_xy is not None \
                or self.seat not in BOLTS or self.seat in known[1]:
            return False
        known[1][self.seat] = None
        pos, R = look_target(bore_xy(self.p.fixture, self.seat), _tool_yaw(self.p._last_q()), BLOCK_TOP_Z,
                             dist=BORE_LOOK_DIST, pixel=BORE_PIXEL)
        path = motion.move_to(self.p._last_q(), pos, R)
        if not path or not all(_safe(q) for q in path):
            return False
        self.push([(q, 1.0) for q in path]); self.p._hold(4, 1.0)
        self.look_q, self.survey_joints, self.bore_waits = path[-1], np.asarray(joints, float).copy(), 0
        self.state = "borelook"
        return True

    def _borelook(self, obs, joints, grip):
        from . import perception
        from .seat_refine import refine_seat
        if not perception.view_settled(joints, self.look_q, True) and self.bore_waits < 3:
            self.bore_waits += 1
            self.p._hold(2); return
        prior = bore_xy(self.p.fixture, self.seat)
        m = refine_seat(_rgb(obs), joints, self.seat, tuple(self.p.fixture))
        ok = m is not None and math.dist(m[:2], prior) < MAX_BORE_FIX
        self.say(f"{self.seat} close-up: {'not measured' if m is None else f'{math.dist(m[:2], prior) * 1000:.1f} mm off the fit'}"
                 f"{'' if ok else '; using the fit'}")
        if ok:
            self.p._bore_seen[1][self.seat] = (float(m[0]), float(m[1]))
        self._start_bolt(self.survey_joints)

    def _start_bolt(self, joints) -> bool:
        laid = self._laid()
        if laid < MAX_LAYDOWNS and not self.stand_in_tray and not self.reacquire and self._maybe_lying():
            self._begin_look()
            self.look_first = self.state == "look"      # no view: _begin_look grasped (as before for laid bolts)
            return True
        return self._start_tall(joints)

    def _maybe_lying(self) -> bool:
        """The survey footprint is a whole lying bolt of the goal's size, clear of the fixture."""
        d, b = self.det, BOLTS[self.bore]
        return (fixture_gap(self.p.fixture, d["xy"]) > LYING_GAP and not d.get("cut", False)
                and 0.7 < d["length"] / (b["length"] + b["head"]) < 1.25
                and 0.5 * b["af"] < d["width"] < 1.35 * b["af"]
                and inspect_path(self.p._last_q(), d["xy"], allow_rotate=True) is not None)

    def _confirms_lying(self, near) -> bool:
        """The close-up, from another place, sees the same footprint on the table (an upright bolt's would shift)."""
        d, b = self.det, BOLTS[self.bore]
        if len(near) != 1:
            return False
        n, total = near[0], b["length"] + b["head"]
        return (not n.get("cut", False) and 0.85 * total < n["length"] < 1.2 * total
                and n["length"] > 1.8 * n["width"] and math.dist(n["xy"], d["xy"]) < 0.015
                and _axis_diff(n["axis_yaw"], d["axis_yaw"]) < math.radians(30))

    def _start_tall(self, joints) -> bool:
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
        self.lay_views = 0
        look = inspect_path(self.p._last_q(), self.lay_xy)
        if look is not None:
            self.push([(q, 1.0) for q in look]); self.p._hold(4, 1.0)
            self.look_q = look[-1]
            self.state = "laylook"
            return
        from . import perception
        self.p._push(motion.joint_path(self.p._last_q(), perception.SURVEY_Q), 1.0); self.p._hold(6, 1.0)
        self.state = "resurvey"

    def _look_laid(self, xy):
        """Restore a top-down camera after the tilted lay-down, then vary its azimuth if needed."""
        from .skill_pocket import look_target
        if self.lay_views >= 3:
            return False
        q0 = self.p._last_q()
        T = geom.gripperframe(q0)
        height = max(T[2, 3], CARRY_Z + .04)
        up = motion.cart_path(q0, [*T[:2, 3], height], T[:3, :3])
        if up is None or not all(_safe(q) for q in up):
            return False
        q = up[-1] if up else q0
        yaw = _tool_yaw(q0) + (math.pi / 2 if self.lay_views else 0.0)
        b = BOLTS[self.bore]
        for delta in (0.0, math.pi):
            # Keep the open pads above even an occupied fixture while changing view.
            p, R = look_target(xy, yaw + delta, TABLE_Z + b["af"] * .7, dist=.40)
            turn = pose_path(q, [*T[:2, 3], height], R)
            if turn is None:
                continue
            across = motion.move_to(turn[-1] if turn else q, [*p[:2], height], R)
            if not across:
                continue
            down = motion.cart_path(across[-1], p, R)
            if down is None:
                continue
            look = up + turn + across + down
            if look and all(_safe(q) for q in look):
                self.push([(q, 1.0) for q in look]); self.p._hold(4, 1.0)
                self.look_q = look[-1]
                self.lay_views += 1
                self.state = "laylook"
                return True
        return False

    def _whole_laid(self, det):
        b = BOLTS[self.bore]
        length = b["length"] + b["head"]
        return (.75 * length <= det["length"] <= 1.35 * length
                and .5 * b["af"] <= det["width"] <= 1.4 * b["af"]
                and (not det.get("cut", False) or .85 * length <= det["length"] <= 1.2 * length))

    def _laylook(self, obs, joints, grip):
        """Close-up at the predicted landing spot of a laid-down bolt; the survey pose is the fallback."""
        from . import perception
        if np.abs(joints - self.look_q).max() > 0.01:
            self.p._hold(3); return
        rgb = _rgb(obs)
        dets = perception.detect_parts(rgb, joints, local=True)
        near = self._lay_candidates(dets, 0.10)
        b = BOLTS[self.bore]
        whole = [d for d in near if self._whole_laid(d)]
        plane_dz = .01
        if not whole:
            for local, contrast in ((True, 20), (False, 20), (True, 12)):
                soft = perception.detect_parts(rgb, joints, plane_dz=.7 * b["af"],
                                               local=local, local_contrast=contrast)
                whole = [d for d in self._lay_candidates(soft, .12) if self._whole_laid(d)]
                if len(whole) == 1:
                    plane_dz = .7 * b["af"]
                    break
        if len(whole) != 1:
            # A fragment is useful for aiming another view, never for locating the bolt's head.
            aim = min(near, key=lambda d: math.dist(d["xy"], self.lay_xy))["xy"] if near else self.lay_xy
            if self._look_laid(aim):
                self.say("laid bolt silhouette incomplete or ambiguous; measuring from another top-down view")
                return
            self.say(f"laid bolt not fully visible near {np.round(self.lay_xy, 3).tolist()}; trying the survey")
            self.p._push(motion.joint_path(self.p._last_q(), perception.SURVEY_Q), 1.0); self.p._hold(6, 1.0)
            self.state = "resurvey"; return
        t = dict(whole[0])
        if getattr(self, "head_dir", None) is not None:
            t = orient_by(t, self.head_dir)
        t = laid_endpoints(t, joints, self.bore, plane_dz)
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
            if self._look_laid(self.lay_xy):
                self.say("laid bolt missing in survey; measuring from a safe top-down view")
                return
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

    def _look(self, obs, joints, grip):
        from . import perception
        if not perception.view_settled(joints, self.look_q, self.reacquire):
            self.p._hold(3); return
        t0 = self.det
        rgb = _rgb(obs)
        dets = perception.detect_parts(rgb, joints, local=True)
        near = [d for d in dets if math.dist(d["xy"], t0["xy"]) < 0.05 and d["length"] > 0.02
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
        if getattr(self, "look_first", False):
            self.look_first = False
            if not self._confirms_lying(near):
                self.say("the close-up does not confirm a lying bolt")
                self._start_tall(joints); return
            self.say("survey and close-up agree: the bolt lies")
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
            t = laid_endpoints(t, joints, self.bore)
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
        if getattr(self, "lay_xy", None) is not None and not self._whole_laid(det):
            if not self._look_laid(det["xy"]):
                self._count_try()
                self._back_to_survey("refusing to grasp a partial laid-bolt silhouette")
            return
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
        else:
            seen = getattr(self.p, "_bore_seen", None)
            if seen is not None and seen[0] == self.p.episode and seen[1].get(seat) is not None:
                info["washer_bore_xy"] = seen[1][seat]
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
