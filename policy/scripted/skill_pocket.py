"""Nut -> hex pocket skill (deterministic, camera based).

1. look:    hover the wrist camera straight over the nut (close-up, ~0.2 m) and fit a hex-prism silhouette to it:
            refined xy, flat yaw (mod 60 deg) and size (across flats -> which pocket).
2. pick:    top-down, fingers across two flats (parallel jaws square the nut up as they close, so after the grasp the
            nut's flat normal is the finger axis), grasp the nut's upper part, lift.
3. insert:  over the pocket, turn the wrist so the finger axis is one of the pocket's flat normals (fixture yaw + 90 deg,
            mod 60), lower the nut until its bottom is just inside the pocket lead-in, open, retreat.

The engine judges: nut on the pocket floor (height within 2 mm), centre within the radial clearance + 1 mm (3.5 mm for
all three pockets), flats within hex_fit_yaw + 1 deg (M24 21.5, M30 14.8, M36 11.9 deg), tilt.
Angles: a nut's "flat yaw" is the heading of one flat's outward normal (= its body x-axis heading), defined mod 60 deg.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from . import geom, ik, motion

TABLE_Z = -0.187
# kit nuts: across flats, thickness (ISO 4032, engine manifest); pockets: the matching seat
NUTS = {
    "nut_m12": (0.018, 0.0108, None), "nut_m16": (0.024, 0.0148, None), "nut_m20": (0.030, 0.0180, None),
    "nut_m24": (0.036, 0.0215, "hex_m24"), "nut_m30": (0.046, 0.0256, "hex_m30"), "nut_m36": (0.055, 0.0310, "hex_m36"),
}
LOOK_DIST = 0.28          # camera -> nut top
LOOK_PIXEL = (320, 70)    # where the nut should appear in the wrist image
LOOK_Z = 0.15             # transfer height for the look / pick approach (gripperframe, base z)
PAD_DROP = 0.131          # gripperframe -> bottom of the closed pads (lying washer grasp: pads just above the table)
GRIP_OVERLAP = 0.013      # how much of the nut's height the pads hold (from its top)
CARRY_Z = 0.15
INSERT_DEPTH = 0.004      # nut bottom this far below the pocket top when we let go (inside the 4 mm lead-in)
NUDGE = False
NUDGE_MIN, NUDGE_MAX = 0.0005, 0.006
RELEASE_DEEP = False
RELEASE_GAP = 0.003
PAD_CLEAR = 0.0025
CLOSE_STEPS, OPEN_STEPS, SETTLE = 16, 10, 6
LOOK_HOLD, LIFT_HOLD = 6, 3
KNOCK_SETTLE = 10             # extra steps before the image after knocking a nut over (it is still rolling)
SIXTY = math.pi / 3
RATIO = 1.3               # part pixels: V over the local background median


def wrap60(a: float) -> float:
    """Angle to (-30, 30] deg."""
    return (a + SIXTY / 2) % SIXTY - SIXTY / 2


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def tool_yaw(q) -> float:
    R = geom.gripperframe(q)[:3, :3]
    return math.atan2(R[1, 1], R[0, 1])     # heading of the finger axis (gripperframe y)


def nearest_yaw(flat_yaw: float, ref: float) -> float:
    """Of flat_yaw + k*60 deg (every one is a flat normal; the gripper is symmetric), the one nearest ref."""
    return ref + wrap60(flat_yaw - ref)


def seat_pose(fixture, seat: str):
    """(x, y, flat normal yaw, top z, floor z) of a hex pocket in base frame."""
    fx, fy, fyaw = fixture
    s = geom.G()["seats_in_fixture_frame"][seat]
    lx, ly = s["local_xy"]
    c, si = math.cos(fyaw), math.sin(fyaw)
    return fx + c * lx - si * ly, fy + si * lx + c * ly, fyaw + s["flat_normal_yaw_rel"], s["top_z"], s["floor_z"]


# ------------------------------------------------------------------ look
def _gf_to_cam() -> np.ndarray:
    G = geom.G()
    return np.linalg.inv(np.asarray(G["tool0_to_gripperframe"])) @ np.asarray(G["tool0_to_wrist_cam"])


def look_target(xy, yaw: float, z_top: float, dist: float = LOOK_DIST, pixel=LOOK_PIXEL):
    """Gripperframe (pos, R) that puts the nut top centre at `pixel` of the wrist image, `dist` from the camera
    (off the image centre, so the arm's own shadow - straight under the wrist - does not fall on the nut)."""
    R = ik.rot_topdown(yaw)
    C = _gf_to_cam()
    Rc = R @ C[:3, :3]
    f = geom.focal("wrist")
    d = np.array([(pixel[0] - 320) / f, -(pixel[1] - 180) / f, -1.0])
    d = Rc @ (d / np.linalg.norm(d))
    p = np.array([xy[0], xy[1], z_top]) - dist * d - R @ C[:3, 3]
    return p, R


def _hex(af: float, yaw: float) -> np.ndarray:
    r = af / math.sqrt(3.0)
    ang = yaw + math.pi / 6 + np.arange(6) * SIXTY      # corners sit 30 deg off the flat normals
    return np.stack([r * np.cos(ang), r * np.sin(ang)], 1)


def _prism_mask(T, f, x, y, yaw, af, thick, shape, off):
    h = _hex(af, yaw) + [x, y]
    pts = np.concatenate([np.c_[h, np.full(6, TABLE_Z)], np.c_[h, np.full(6, TABLE_Z + thick)]])
    uv, _ = geom.project(T, f, pts)
    uv = (uv - off).astype(np.float32)
    m = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(uv).astype(np.int32), 1)
    return m


def part_mask(rgb: np.ndarray, robot: np.ndarray | None) -> np.ndarray:
    """Grey, bright, unsaturated pixels (the printed parts), not the robot or the cyan fixture."""
    from .perception import cyan_mask
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    s, v = hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    excl = cv2.dilate(cyan_mask(rgb), np.ones((9, 9), np.uint8)).astype(bool)
    if robot is not None:
        excl |= robot
    # brighter than the local background (robust to the arm's shadow, which darkens nut and table alike)
    vf = v.astype(np.uint8).copy()
    vf[excl] = int(np.median(v[~excl]))
    bg = cv2.medianBlur(cv2.resize(vf, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA), 31)
    bg = cv2.resize(bg, (v.shape[1], v.shape[0]), interpolation=cv2.INTER_LINEAR).astype(float)
    m = (((v > bg * RATIO) & (v > bg + 25)) & (s < 75) & ~excl).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return m


def measure_nut(rgb: np.ndarray, joints, xy_guess, robot: np.ndarray | None = None, sizes=None, hull: bool = False):
    """Fit a lying hex nut (x, y, flat yaw, size) to the close-up wrist image. Returns a dict or None."""
    T, f = geom.wrist_camera(joints), geom.focal("wrist")
    m = part_mask(rgb, robot)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, 8)
    if n <= 1:
        return None
    uv0, _ = geom.project(T, f, np.array([[xy_guess[0], xy_guess[1], TABLE_Z + 0.02]]))
    uv0 = uv0[0]
    best, bd = None, 1e9
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] < 150:
            continue
        d = float(np.hypot(*(cent[k] - uv0)))
        if d < bd:
            best, bd = k, d
    if best is None:
        return None
    blob = (lab == best).astype(np.uint8)
    cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if hull:
        # a lying nut's silhouette (a projected hex prism) is convex: fill the shaded side faces the brightness test
        # can miss next to the arm's shadow (h04 s6: a C-shaped blob, overlap 0.47 -> 0.82)
        cv2.fillConvexPoly(blob, cv2.convexHull(np.vstack(cnts)), 1)
    else:
        cv2.drawContours(blob, cnts, -1, 1, -1)                 # fill the bore
    x0, y0, w, h = cv2.boundingRect(blob)
    pad = 25
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(rgb.shape[1], x0 + w + 2 * pad), min(rgb.shape[0], y0 + h + 2 * pad)
    obs = blob[y0:y1, x0:x1].astype(bool)
    off = np.array([x0, y0], float)
    shape = obs.shape
    # start: centroid of the blob's pixels on the nut's mid plane; size candidates from the kit
    ys, xs = np.where(blob)
    sizes = sizes or [k for k, v in NUTS.items() if v[2]]

    def score(x, y, yaw, name):
        af, th, _ = NUTS[name]
        mm = _prism_mask(T, f, x, y, yaw, af, th, shape, off).astype(bool)
        u = float((mm | obs).sum()) or 1.0
        return float((mm & obs).sum()) / u

    res = []
    for name in sizes:
        th = NUTS[name][1]
        c = geom.to_plane(T, f, np.array([[xs.mean(), ys.mean()]], float), TABLE_Z + 0.5 * th)[0, :2]
        cur, cs = (float(c[0]), float(c[1]), 0.0), -1.0
        for yaw in np.radians(np.arange(0, 60, 4)):
            sc = score(cur[0], cur[1], yaw, name)
            if sc > cs:
                cs, best_yaw = sc, yaw
        cur = (cur[0], cur[1], best_yaw)
        for span, step, yspan, ystep in ((0.006, 0.002, math.radians(4), math.radians(2)),
                                         (0.002, 0.001, math.radians(2), math.radians(1)),
                                         (0.001, 0.0005, math.radians(1), math.radians(0.5))):
            improved = True
            while improved:
                improved = False
                cx, cy, cyaw = cur
                for x in np.arange(cx - span, cx + span + 1e-9, step):
                    for y in np.arange(cy - span, cy + span + 1e-9, step):
                        for yaw in np.arange(cyaw - yspan, cyaw + yspan + 1e-9, ystep):
                            sc = score(x, y, yaw, name)
                            if sc > cs + 1e-6:
                                cs, cur, improved = sc, (float(x), float(y), float(yaw)), True
        res.append((cs, name, cur))
    res.sort(reverse=True)
    cs, name, (x, y, yaw) = res[0]
    return {"xy": [x, y], "flat_yaw": wrap60(yaw), "kind": name, "iou": cs,
            "all": [(round(s, 3), nm) for s, nm, _ in res]}


# ------------------------------------------------------------------ plans (lists of (absolute joint target, gripper))
def _steps(qs, g):
    return [(np.asarray(q, float), None if g is None else float(g)) for q in qs]


def _hold(steps, n, g=None):
    q, g0 = steps[-1]
    return [(q, g0 if g is None else g)] * n


def plan_look(q0, xy_guess, yaw_pref: float | None = None):
    """Joint path from q0 to the close-up view of a nut lying near xy_guess (gripper open). None if out of reach."""
    yaw = tool_yaw(q0) if yaw_pref is None else yaw_pref
    p, R = look_target(xy_guess, yaw, TABLE_Z + 0.026)
    a = motion.move_to(q0, p, R)
    if a is None:
        return None
    out = _steps(a, 1.0)
    return out + _hold(out, LOOK_HOLD)


def grasp_z(kind: str) -> float:
    """Gripperframe height for holding the top GRIP_OVERLAP of a lying nut."""
    thick = NUTS[kind][1]
    return TABLE_Z + thick - min(GRIP_OVERLAP, thick - 0.002) + PAD_DROP


def plan_pick(q0, nut: dict, flat_offset: float = 0.0, split: bool = False):
    """Approach above the nut with the fingers across two flats, descend, close, lift a little. Returns (steps, R).
    flat_offset = SIXTY grasps across the next pair of flats instead (a retry)."""
    yaw = nearest_yaw(nut["flat_yaw"], tool_yaw(q0)) + flat_offset
    # the gripper is symmetric about pi: of yaw / yaw + pi take the one nearer the current wrist (less turning)
    yaw = min((yaw, yaw + math.pi, yaw - math.pi), key=lambda v: abs(_wrap(v - tool_yaw(q0))))
    R = ik.rot_topdown(yaw)
    x, y = nut["xy"]
    z = grasp_z(nut["kind"])
    a = motion.move_to(q0, [x, y, LOOK_Z], R)
    if a is None:
        return None, None
    b = motion.cart_path(a[-1], [x, y, z], R)
    if b is None:
        return None, None
    out = _steps(a, 1.0) + _steps(b, 1.0)
    out += _hold(out, SETTLE)
    if split:            # stop open at the grasp pose (the caller corrects the arm's offset, then plan_close_lift)
        return out, R, (x, y, z)
    rest = plan_close_lift(out[-1][0], R, (x, y, z))
    if rest is None:
        return None, None
    return out + rest, R


def plan_close_lift(q, R, pos):
    out = [(np.asarray(q, float), 1.0)]
    out = _hold(out, CLOSE_STEPS, 0.0)
    c = motion.cart_path(out[-1][0], [pos[0], pos[1], pos[2] + 0.03], R)
    if c is None:
        return None
    out += _steps(c, 0.0)
    return out + _hold(out, LIFT_HOLD)


def plan_open_retreat(q, R, pos):
    """Let go and lift away."""
    out = _hold([(np.asarray(q, float), 0.0)], OPEN_STEPS, 1.0)
    r = motion.cart_path(out[-1][0], [pos[0], pos[1], CARRY_Z], R)
    if r is not None:
        out += _steps(r, 1.0)
    return out


def plan_nudge(q_cmd, joints, pos, R, cap: float = NUDGE_MAX):
    """The arm settles a few mm off its command (gravity, ~3 mm at the low poses): command pos + (pos - actual) in xy
    so the gripper itself ends at pos. Returns (steps, error m)."""
    actual = geom.gripperframe(np.asarray(joints, float))[:3, 3]
    err = np.array([pos[0] - actual[0], pos[1] - actual[1]])
    n = float(np.linalg.norm(err))
    if n < NUDGE_MIN or n > cap:
        return [], n
    cmd = geom.gripperframe(np.asarray(q_cmd, float))[:3, 3]
    path = motion.cart_path(q_cmd, [cmd[0] + err[0], cmd[1] + err[1], cmd[2]], R, step=0.002)
    if path is None:
        return [], n
    return _steps(path, None), n


def plan_insert(q0, fixture, kind: str, seat: str | None = None, slow: float = 0.004, xy=None, wiggle: float = 0.0,
                split: bool = False):
    """Carry the held nut over its pocket, square the fingers to a pocket flat normal, lower it into the lead-in,
    let go, retreat. Returns steps or None."""
    seat = seat or NUTS[kind][2]
    sx, sy, flat, top_z, floor_z = seat_pose(fixture, seat)
    if xy is not None:                                   # measured from the pocket close-up
        sx, sy = xy
    thick = NUTS[kind][1]
    ty = tool_yaw(q0)
    yaw = nearest_yaw(flat, ty)
    R = ik.rot_topdown(yaw)
    p = geom.gripperframe(q0)[:3, 3]
    q = np.asarray(q0, float)
    out = []
    up = motion.cart_path(q, [p[0], p[1], CARRY_Z], ik.rot_topdown(ty))
    if up is None:
        return None
    out += _steps(up, 0.0)
    a = motion.move_to(out[-1][0], [sx, sy, CARRY_Z], R)
    if a is None:
        return None
    out += _steps(a, 0.0)
    # held nut: bottom = gripperframe - PAD_DROP - (thick - overlap); release with its bottom INSERT_DEPTH into the pocket
    hold_below = PAD_DROP + thick - min(GRIP_OVERLAP, thick - 0.002)
    if RELEASE_DEEP:   # carry the nut down the pocket, let go RELEASE_GAP above the floor: placed, not dropped
        z_rel = floor_z + RELEASE_GAP + hold_below
        z_rel = max(z_rel, top_z + PAD_CLEAR + PAD_DROP)  # the pads stay clear of the fixture's top face
    else:
        z_rel = top_z - INSERT_DEPTH + hold_below
        z_rel = max(z_rel, top_z + 0.003 + PAD_DROP)      # the pads stay clear of the fixture's top face
    b = motion.cart_path(out[-1][0], [sx, sy, z_rel + 0.03], R)
    if b is None:
        return None
    out += _steps(b, 0.0)
    c = motion.cart_path(out[-1][0], [sx, sy, z_rel], R, step=slow)
    if c is None:
        return None
    out += _steps(c, 0.0)
    if wiggle > 0:
        # search wiggle at the release height (a retry): a small square around the pocket centre, a little lower each
        # corner, so a nut caught on the lead-in finds the opening; back to the centre before letting go
        for k, (dx, dy) in enumerate(((1, 0), (0, 1), (-1, 0), (0, -1), (0, 0))):
            w = motion.cart_path(out[-1][0], [sx + wiggle * dx, sy + wiggle * dy, z_rel - 0.0005 * (k + 1)], R, step=0.002)
            if w is None:
                break
            out += _steps(w, 0.0) + _hold(_steps(w, 0.0), 2)
    out += _hold(out, SETTLE)
    if split:            # stop holding at the release pose (the caller corrects the arm's offset, then opens)
        return out, R, (sx, sy, z_rel)
    return out + plan_open_retreat(out[-1][0], R, (sx, sy, z_rel))


# ------------------------------------------------------------------ a nut standing on a side flat: knock it over first
def measure_standing(rgb: np.ndarray, joints, xy_guess, robot: np.ndarray | None = None):
    """Footprint of a nut standing on edge, from the close-up: centre xy, the heading of its axis (the short side of
    its top-view rectangle), and which kit nut it is (from that short side = its thickness). Returns a dict or None."""
    T, f = geom.wrist_camera(joints), geom.focal("wrist")
    m = part_mask(rgb, robot)
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, 8)
    uv0, _ = geom.project(T, f, np.array([[xy_guess[0], xy_guess[1], TABLE_Z + 0.02]]))
    ks = [k for k in range(1, n) if stats[k, cv2.CC_STAT_AREA] >= 150]
    if not ks:
        return None
    k = min(ks, key=lambda k: float(np.hypot(*(cent[k] - uv0[0]))))
    cnts, _ = cv2.findContours((lab == k).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    kind = "nut_m30"
    for _ in range(2):          # project the outline onto the nut's top (its across-flats height), re-size, repeat
        height = NUTS[kind][0]
        pts = geom.to_plane(T, f, cnts[0][:, 0, :].astype(float), TABLE_Z + height)[:, :2].astype(np.float32)
        (cx, cy), (w, h), ang = cv2.minAreaRect(pts)
        kind = min((k2 for k2, v in NUTS.items() if v[2]), key=lambda k2: abs(NUTS[k2][1] - min(w, h)))
    a = math.radians(ang)
    axis = a if w < h else a + math.pi / 2          # direction of the short side = the nut's axis
    return {"xy": [float(cx), float(cy)], "axis_yaw": _wrap(axis), "dims": sorted([float(w), float(h)]), "kind": kind}


def plan_knock(q0, nut: dict, fixture, travel: float = 0.07):
    """Push a nut standing on edge over (along its axis, away from the fixture) with the closed fingers near its top
    (its height = across flats of the size measured from the footprint), so it tips rather than slides."""
    height, thick, _ = NUTS[nut.get("kind") or "nut_m30"]
    x, y = nut["xy"]
    a = nut["axis_yaw"]
    d = np.array([math.cos(a), math.sin(a)])
    to_fix = np.array([fixture[0] - x, fixture[1] - y])
    if d @ to_fix > 0:                                # push away from the fixture
        d, a = -d, a + math.pi
    nx, ny = x + d[0] * travel, y + d[1] * travel
    if ny < -0.54 or nx > 0.88 or nx < 0.32:          # never tip a nut into the workspace wall
        d, a = -d, a + math.pi
    yaw = min((a, a + math.pi, a - math.pi), key=lambda v: abs(_wrap(v - tool_yaw(q0))))   # finger axis along the push
    R = ik.rot_topdown(yaw)
    z = TABLE_Z + height - 0.010 + PAD_DROP           # pads' lower edge 10 mm under its top (lower, an M24 slides)
    start = np.array([x, y]) - d * (0.5 * thick + 0.035)
    end = np.array([x, y]) + d * (travel - 0.5 * thick - 0.035)
    out = []
    q = np.asarray(q0, float)
    a1 = motion.move_to(q, [start[0], start[1], LOOK_Z], R)
    if a1 is None:
        return None, None
    out += _steps(a1, 0.0)
    for target, step in (([start[0], start[1], z], 0.008), ([end[0], end[1], z], 0.004), ([end[0], end[1], LOOK_Z], 0.008)):
        p = motion.cart_path(out[-1][0], target, R, step=step)
        if p is None:
            return None, None
        out += _steps(p, 0.0)
    out += _hold(out, 3)
    landing = np.array([x, y]) + d * (0.5 * height + 0.5 * thick)    # it tips over its far bottom edge
    return out, [float(landing[0]), float(landing[1])]


# ------------------------------------------------------------------ the skill as a seat skill: run(policy, goal, obs, joints)
# Registered as ScriptedTray.SEAT_SKILLS["hex_m24" | "hex_m30" | "hex_m36"]. It queues motion on the policy and continues
# itself through policy.phase = "skill" / policy.skill(policy, obs, joints) (a two-line dispatch in policy._step).
# When the nut is released it counts the goal (policy.placed += 1 if the policy tracks goals) and goes back to the survey.
HELD = (0.12, 0.92)       # proprio gripper after closing: ~0.07 = closed on nothing, 1.0 = never closed
MAX_ATTEMPTS = 3
MAX_KNOCKS = 2
EDGE_RATIO = 0.78         # footprint short/long side: on edge 0.5-0.71 seen, a lying hex >= 0.87 (af / corners)
# proprio gripper reading when closed across the flats of a lying nut (identical over 68 suite grasps); a nut held on
# edge reads otherwise (fixture reps 2/4: an M30 on edge read 0.40)
GRIP_FLAT = {"nut_m24": 0.29, "nut_m30": 0.36, "nut_m36": 0.42}
GRIP_TOL = 0.015
MAX_PUTDOWNS = 2
RELOOK_IOU = 0.5          # a close-up hex fit below this: look again (from another wrist heading) before picking
MAX_RELOOKS = 2


class _State:
    def __init__(self, episode):
        self.episode, self.attempts, self.knocks = episode, 0, 0
        self.target, self.look_q, self.seat = None, None, None
        self.goal_seat, self.fixed_seat = None, False
        self.relooks = 0
        self.putdowns = 0
        self.hold_pose = None
        self.variant = 0                  # goal["attempt"]: 0 normal, 1 other flats, 2+ re-look pocket + slow + wiggle


def _state(policy) -> _State:
    st = getattr(policy, "_pocket_state", None)
    if st is None or st.episode != policy.episode:
        st = policy._pocket_state = _State(policy.episode)
    return st


def _rgb(obs) -> np.ndarray:
    import base64
    import io
    from PIL import Image
    with Image.open(io.BytesIO(base64.b64decode(obs["images"]["wrist"]))) as im:
        return np.asarray(im.convert("RGB"))


def _queue(policy, steps) -> None:
    for q, g in steps:
        g = policy.gripper if g is None else float(g)          # None: keep the gripper as it is
        policy.queue.append((np.asarray(q, float), g))
        policy.gripper = g


def _to_survey(policy, then: str = "survey") -> None:
    from .perception import SURVEY_Q
    policy._push(motion.joint_path(policy._last_q(), SURVEY_Q), 1.0)
    policy._hold(6, 1.0)
    policy.phase = then


def _fmt(d) -> dict:
    return {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items() if k != "all"}


_SIZE_SEAT = {24: "hex_m24", 30: "hex_m30", 36: "hex_m36"}
EVIDENCE_MIN = 0.08       # goal-image change of a pocket that marks it as the goal's (planner "filled" uses 0.25)


def seat_is_fixed(goal: dict, evidence=None) -> bool:
    """Did the goal's pocket come from the goal image or the instruction (keep it), not from the nut's size?
    goal["seat_from"] ("evidence" / "text" / "size") when the planner gives it; else the pocket the goal image
    changes most (planner.GoalEvidence.seat_change >= EVIDENCE_MIN); else a pocket that is not the one the planner's own size estimate maps to
    must have come from evidence or text."""
    src = goal.get("seat_from")
    if src is not None:
        return src in ("evidence", "text")
    seat, size = goal.get("seat"), goal.get("size")
    try:
        ch = getattr(evidence, "seat_change", None) or {}
        pockets = {k: v for k, v in ch.items() if k in _SIZE_SEAT.values()}
        if pockets and seat in pockets and pockets[seat] >= EVIDENCE_MIN and pockets[seat] >= max(pockets.values()):
            return True               # the goal image changes this pocket most (weakly too: a small nut shows less)
    except Exception:  # pragma: no cover - evidence is optional
        pass
    if seat not in _SIZE_SEAT.values() or size is None:
        return False
    return _SIZE_SEAT.get(int(round(size))) != seat


def pocket_af(seat: str) -> float:
    return float(geom.G()["seats_in_fixture_frame"][seat]["across_flats"])


def choose_seat(kind: str, goal_seat: str | None, fixed: bool) -> str:
    """The pocket to use for a nut of the measured `kind`. A fixed goal pocket (goal image / instruction) is kept when
    the nut fits it (smaller or equal: the engine allows a small nut loose in a bigger pocket); a larger nut never
    goes into a smaller pocket (its own-size pocket instead). Without a fixed pocket: the nut's own-size pocket."""
    own = NUTS[kind][2]
    if goal_seat in _SIZE_SEAT.values():
        fits = NUTS[kind][0] < pocket_af(goal_seat)
        if fixed and fits:
            return goal_seat
        if own is None and fits:          # a kit nut with no pocket of its own (M12-M20): the goal's, if it fits
            return goal_seat
    return own or goal_seat or "hex_m30"


def run(policy, goal: dict, obs, joints) -> None:
    """Start the skill for goal = {part: survey detection (xy, flat_yaw, hole, width, axis_yaw), seat: hex_mXX, ...}."""
    st = _state(policy)
    det = goal["part"]
    if st.attempts >= MAX_ATTEMPTS:
        policy._say("pocket: out of attempts"); policy.phase = "done"; return
    st.variant = int(goal.get("attempt") or 0)
    st.seat = st.goal_seat = goal.get("seat")
    st.fixed_seat = seat_is_fixed(goal, getattr(policy, "evidence", None))
    st.matching_size_select = goal.get("matching_size_select")
    st.source_size_seat = _SIZE_SEAT.get(goal.get("size"), st.goal_seat)
    st.target = {"xy": list(det["xy"]), "flat_yaw": det.get("flat_yaw", 0.0), "survey": det,
                 "standing": det.get("hole", 1.0) < 0.03 and det.get("width", 1.0) < 0.04 and st.knocks < MAX_KNOCKS}
    steps = plan_look(policy._last_q(), det["xy"])
    policy._say(f"pocket: attempt {st.variant}: nut at {[round(v, 3) for v in det['xy']]} -> {st.seat}; look {None if steps is None else len(steps)} steps")
    if steps is None:
        policy.phase = "done"; return
    _queue(policy, steps)
    st.look_q = steps[-1][0]
    policy.skill, policy.phase = _look_and_pick, "skill"


def _look_and_pick(policy, obs, joints) -> None:
    from .perception import _robot_mask, view_settled

    st = _state(policy)
    if not view_settled(joints, st.look_q, getattr(policy, "placed", 0) > 0):
        policy._hold(3); return
    rgb = _rgb(obs)
    from .perception import _robot_mask
    mask = _robot_mask()
    m = measure_nut(rgb, joints, st.target["xy"], mask)
    if m is None or m["iou"] < 0.85:                            # poor fit: refit on the blob's convex hull
        mh = measure_nut(rgb, joints, st.target["xy"], mask, hull=True)
        if mh is not None and (m is None or mh["iou"] > m["iou"]):
            m = mh
    lying = m is not None and m["iou"] >= 0.85                 # a clean hex in the close-up: it lies flat
    s = measure_standing(rgb, joints, st.target["xy"], mask) if not lying and st.knocks < MAX_KNOCKS else None
    if s is not None:
        # On edge, decided here whatever the survey said (from the whole-table view a nut on edge can look 53 mm
        # wide: fixture reps 2 and 4 picked one on edge and released it on edge into hex_m30): an elongated footprint
        # (short/long < EDGE_RATIO; a squarish one lies flat, the hex fit was just poor), confirmed as a kit nut on a
        # side flat (short side = its thickness, long side between its across-flats and its corners) near the target.
        # The nut's size need not match the goal pocket (size swaps; a close-up size error).
        short, long = s["dims"]
        af, thick, _ = NUTS[s["kind"]]
        edge = (short < EDGE_RATIO * long and abs(short - thick) < 0.005
                and af - 0.006 < long < af / math.cos(math.pi / 6) + 0.006
                and math.dist(s["xy"], st.target["xy"]) < 0.03)
    else:
        edge = st.target["standing"] and not lying and st.knocks < MAX_KNOCKS
    if edge:                                                    # on edge: knock it flat, then look again
        policy._say(f"pocket: nut on edge {s}; knocking it over")
        if s is None:
            s = {"xy": st.target["xy"], "axis_yaw": st.target["survey"].get("axis_yaw", 0.0) + math.pi / 2}
        steps, landing = plan_knock(policy._last_q(), s, policy.fixture)
        st.knocks += 1
        if steps is None:
            policy._say("pocket: no knock plan"); policy.phase = "done"; return
        _queue(policy, steps)
        # carry on here (the planner may not re-find a nut that just moved): look where it should have landed,
        # after it has stopped rolling
        look = plan_look(steps[-1][0], landing)
        if look is not None:
            look += _hold(look, KNOCK_SETTLE)
        if look is None:
            _to_survey(policy); return
        _queue(policy, look)
        st.target.update(xy=landing, standing=st.knocks < MAX_KNOCKS)
        st.look_q = look[-1][0]
        return
    policy._say(f"pocket: close-up {None if m is None else _fmt(m)}")
    if (m is None or m["iou"] < RELOOK_IOU) and st.relooks < MAX_RELOOKS:   # poor view: look again, centred on it
        st.relooks += 1
        where = m["xy"] if m is not None else st.target["xy"]
        look = plan_look(policy._last_q(), where, yaw_pref=tool_yaw(policy._last_q()) + math.radians(30) * st.relooks)
        if look is not None:
            policy._say(f"pocket: poor close-up fit; re-looking at {[round(v, 3) for v in where]} ({st.relooks}/{MAX_RELOOKS})")
            _queue(policy, look)
            st.target["xy"] = list(where)
            st.look_q = look[-1][0]
            return
    if st.matching_size_select:
        measured = NUTS[m["kind"]][2] if m is not None else None
        matches = measured == st.source_size_seat
        if measured and m["iou"] >= 0.85 and math.dist(m["xy"], st.target["xy"]) < 0.035:
            matches = matches or ((st.matching_size_select == "small" and measured < st.source_size_seat)
                                  or (st.matching_size_select == "large" and measured > st.source_size_seat))
        if m is None or m["iou"] < 0.5 or not matches:
            policy._say("pocket: close-up did not confirm the requested size")
            _to_survey(policy, "done"); return
    if m is None or m["iou"] < 0.5:                             # fall back on the survey estimate
        m = {"xy": st.target["xy"], "flat_yaw": st.target["flat_yaw"],
             "kind": next((k for k, v in NUTS.items() if v[2] == st.seat), "nut_m30")}
    elif st.seat and NUTS[m["kind"]][2] != st.seat:
        policy._say(f"pocket: close-up says {m['kind']}, plan said {st.seat}")
    st.target.update(m)
    if NUDGE:
        steps, R, pos = plan_pick(policy._last_q(), st.target, flat_offset=SIXTY if st.variant == 1 else 0.0, split=True)
    else:
        (steps, R), pos = plan_pick(policy._last_q(), st.target, flat_offset=SIXTY if st.variant == 1 else 0.0), None
    if steps is None:
        policy._say("pocket: no pick plan"); policy.phase = "done"; return
    _queue(policy, steps)
    st.attempts += 1
    if NUDGE:
        st.hold_pose = (R, pos)
        policy.skill = _nudge_and_grasp
    else:
        policy.skill = _check_and_insert


def _nudge_and_grasp(policy, obs, joints) -> None:
    st = _state(policy)
    R, pos = st.hold_pose
    steps, err = plan_nudge(policy._last_q(), joints, pos, R)
    if steps:
        _queue(policy, steps); _queue(policy, _hold(steps, SETTLE))
    rest = plan_close_lift(policy._last_q(), R, pos)
    policy._say(f"pocket: grasp pose off by {err * 1000:.1f} mm{' (nudged)' if steps else ''}")
    if rest is None:
        policy.phase = "done"; return
    _queue(policy, rest)
    policy.skill = _check_and_insert


def _check_and_insert(policy, obs, joints) -> None:
    st = _state(policy)
    grip = float(obs["proprio"]["gripper"])
    if not HELD[0] < grip < HELD[1]:
        policy._say(f"pocket: grasp missed (gripper {grip:.2f}); attempt {st.attempts}/{MAX_ATTEMPTS}")
        _to_survey(policy, "survey" if st.attempts < MAX_ATTEMPTS else "done")
        return
    flat = [k for k, g in GRIP_FLAT.items() if abs(grip - g) <= GRIP_TOL]
    if st.target["kind"] not in flat:
        if flat:          # the jaws span a flat nut of another size: trust the gripper over the close-up size
            policy._say(f"pocket: gripper {grip:.2f} = a flat {flat[0]}, not {st.target['kind']}; using {flat[0]}")
            st.target["kind"] = flat[0]
        elif st.putdowns < MAX_PUTDOWNS:   # held on edge: put it down standing, knock it flat, look again
            st.putdowns += 1
            q_hold = policy._last_q()
            p = geom.gripperframe(q_hold)[:3, 3]
            edge = held_edge(grip, tool_yaw(q_hold))
            kind = edge["kind"] if edge else st.target["kind"]
            steps = plan_putdown(q_hold, kind)
            knock, landing = (plan_knock(steps[-1][0], {"xy": [p[0], p[1]], "axis_yaw": edge["axis_yaw"], "kind": kind},
                                         policy.fixture) if edge and steps is not None else (None, None))
            where = landing if knock is not None else (p[0], p[1])
            last = knock[-1][0] if knock is not None else (steps[-1][0] if steps is not None else None)
            look = plan_look(last, where) if last is not None else None
            policy._say(f"pocket: gripper {grip:.2f} fits no flat nut ({st.target['kind']} would be "
                        f"{GRIP_FLAT.get(st.target['kind'])}): held on edge {edge}; putting it down"
                        f"{', knocking it flat' if knock is not None else ''}, looking again")
            if steps is None or look is None:
                policy.phase = "done"; return
            _queue(policy, steps)
            if knock is not None:
                _queue(policy, knock); st.knocks += 1
            _queue(policy, look + _hold(look, KNOCK_SETTLE))
            st.target.update(xy=[float(where[0]), float(where[1])], standing=knock is None)
            st.look_q = look[-1][0]
            policy.skill = _look_and_pick
            return
    st.seat = choose_seat(st.target["kind"], st.goal_seat, st.fixed_seat)
    if any(g["seat"] == st.seat for g in getattr(policy, "done_goals", ())):
        policy._say("pocket: measured seat already used")
        _to_survey(policy, "done"); return
    if st.seat != st.goal_seat:
        policy._say(f"pocket: {st.target['kind']} -> {st.seat} (goal said {st.goal_seat}, "
                    f"{'fixed' if st.fixed_seat else 'by size'})")
    if not POCKET_LOOK and st.variant < 2:
        _insert(policy, st, None); return
    steps = plan_look_pocket(policy._last_q(), policy.fixture, st.seat)
    policy._say(f"pocket: holding the nut (gripper {grip:.2f}); looking at {st.seat}: {None if steps is None else len(steps)} steps")
    if steps is None:                                   # no view: insert on the fixture estimate
        _insert(policy, st, None); return
    _queue(policy, steps)
    st.look_q = steps[-1][0]
    policy.skill = _look_pocket_and_insert


def _look_pocket_and_insert(policy, obs, joints) -> None:
    from .perception import view_settled

    st = _state(policy)
    if not view_settled(joints, st.look_q, getattr(policy, "placed", 0) > 0):
        policy._hold(3); return
    sx, sy, flat, _, _ = seat_pose(policy.fixture, st.seat)
    m = measure_pocket(_rgb(obs), joints, (sx, sy), flat, st.seat)
    min_shift = 0.0 if st.variant >= 2 else POCKET_MIN_SHIFT      # a retry trusts any good pocket fit
    ok = m is not None and m["score"] < POCKET_MAX_COST and min_shift < m["shift"] < POCKET_MAX_SHIFT
    policy._say(f"pocket: {st.seat} close-up {None if m is None else _fmt(m)} -> {'use' if ok else 'ignore'}")
    _insert(policy, st, m["xy"] if ok else None)


def _insert(policy, st, xy) -> None:
    retry = st.variant >= 2
    res = plan_insert(policy._last_q(), policy.fixture, st.target["kind"], st.seat, xy=xy,
                      slow=0.002 if retry else 0.004, wiggle=0.0015 if retry else 0.0, split=NUDGE)
    steps = res[0] if NUDGE and res is not None else res
    policy._say(f"pocket: insert into {st.seat}: {None if steps is None else len(steps)} steps")
    if steps is None:
        policy.phase = "done"; return
    _queue(policy, steps)
    if NUDGE:
        st.hold_pose = (res[1], res[2])
        policy.skill = _nudge_and_release
    else:
        policy.skill = _finish


def _nudge_and_release(policy, obs, joints) -> None:
    st = _state(policy)
    R, pos = st.hold_pose
    steps, err = plan_nudge(policy._last_q(), joints, pos, R)
    if steps:
        _queue(policy, steps); _queue(policy, _hold(steps, SETTLE))
    policy._say(f"pocket: release pose off by {err * 1000:.1f} mm{' (nudged)' if steps else ''}")
    _queue(policy, plan_open_retreat(policy._last_q(), R, pos))
    policy.skill = _finish


def _finish(policy, obs, joints) -> None:
    if getattr(policy, "n_goals", None):          # the planner's policy: count it and re-survey for the next goal
        if getattr(policy, "goal", None) is not None:
            policy.goal = {**policy.goal, "seat": _state(policy).seat}
        policy.placed += 1
        _to_survey(policy)
    else:
        policy.phase = "done"


SEAT_SKILLS = {"hex_m24": run, "hex_m30": run, "hex_m36": run}


def held_width(grip: float) -> float:
    """Jaw opening (m) from the proprio gripper reading, fitted on lying-nut grasps (36 / 46 / 55 mm -> .29 / .36 / .42)."""
    return (grip - 0.0437) / 6.84


def held_edge(grip: float, finger_yaw: float):
    """How a nut is held when the reading fits no flat nut: across its two faces (width = a kit nut's thickness; its
    axis along the finger axis) or across the hex with its axis level (width between across-flats and corners; axis
    across the fingers). Returns {kind, axis_yaw} or None."""
    w = held_width(grip)
    pocket_nuts = [k for k, v in NUTS.items() if v[2]]
    k = min(pocket_nuts, key=lambda k: abs(NUTS[k][1] - w))
    if abs(NUTS[k][1] - w) < 0.003:
        return {"kind": k, "axis_yaw": finger_yaw, "width": w}
    for k in pocket_nuts:
        af = NUTS[k][0]
        if af - 0.002 < w < af / math.cos(math.pi / 6) + 0.003:
            return {"kind": k, "axis_yaw": finger_yaw + math.pi / 2, "width": w}
    return None


def plan_putdown(q0, kind: str):
    """Set a held nut back down where it is (released low enough for any way it can hang in the jaws: its bottom at
    most a few mm above the table even if held across its corners), open, lift to LOOK_Z."""
    af, thick, _ = NUTS[kind]
    corner = 2.0 * af / math.sqrt(3.0)
    R = geom.gripperframe(q0)[:3, :3]
    p = geom.gripperframe(q0)[:3, 3]
    z = grasp_z(kind) + (corner - thick) + 0.004
    d = motion.cart_path(q0, [p[0], p[1], max(z, p[2] - 0.2)], R)
    if d is None:
        return None
    out = _steps(d, 0.0)
    out += _hold(out, SETTLE) + _hold(out, OPEN_STEPS, 1.0)
    u = motion.cart_path(out[-1][0], [p[0], p[1], LOOK_Z], R)
    if u is None:
        return None
    return out + _steps(u, 1.0)


# ------------------------------------------------------------------ pocket close-up (corrects the fixture-pose error)
POCKET_LOOK = True         # seat xy error 3.0 -> 0.8 mm (median); it saves the nut from landing on the lead-in when the
                           # fixture fit is off (rotated fixture, h04 s4), but small corrections did not raise quality
POCKET_MIN_SHIFT = 0.002
POCKET_MAX_SHIFT = 0.008   # a fit further than this from the fixture estimate is not trusted
POCKET_MAX_COST = 2.5      # mean edge distance (px) of a trusted fit


def plan_look_pocket(q0, fixture, seat: str):
    """Lift the held nut to carry height, then put the pocket at LOOK_PIXEL of the wrist camera."""
    sx, sy, flat, top_z, _ = seat_pose(fixture, seat)
    ty = tool_yaw(q0)
    p = geom.gripperframe(q0)[:3, 3]
    up = motion.cart_path(q0, [p[0], p[1], CARRY_Z], ik.rot_topdown(ty))
    if up is None:
        return None
    lp, R = look_target((sx, sy), nearest_yaw(flat, ty), top_z)
    a = motion.move_to(up[-1], lp, R)
    if a is None:
        return None
    out = _steps(up, 0.0) + _steps(a, 0.0)
    return out + _hold(out, LOOK_HOLD)


def _pocket_model(seat: str, n: int = 24) -> list[tuple[np.ndarray, float]]:
    """The pocket's visible hex edges in its own frame (flat normal along +x): the lead-in mouth on the top face and
    the lead-in's lower edge. Returns [(points (k,2) in the seat frame, z)]."""
    s = geom.G()["seats_in_fixture_frame"][seat]
    a, ch, top = 0.5 * s["across_flats"], s["chamfer"], s["top_z"]
    out = []
    for apo, z in ((a + ch, top), (a, top - ch)):
        r = apo / math.cos(math.pi / 6)
        corners = [np.array([r * math.cos(math.pi / 6 + k * SIXTY), r * math.sin(math.pi / 6 + k * SIXTY)]) for k in range(7)]
        pts = np.concatenate([np.linspace(corners[k], corners[k + 1], n, endpoint=False) for k in range(6)])
        out.append((pts, z))
    return out


def measure_pocket(rgb: np.ndarray, joints, xy_guess, flat_yaw: float, seat: str, span: float = 0.008):
    """Fit the pocket's hex edges (chamfer matching on Canny edges) near the expected pose. Returns
    {xy, flat_yaw, score (mean edge distance, px), shift (m)} or None."""
    T, f = geom.wrist_camera(joints), geom.focal("wrist")
    grey = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (3, 3), 0)
    edges = cv2.Canny(grey, 30, 90)
    dist = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
    H, W = dist.shape
    model = _pocket_model(seat)

    def cost(x, y, yaw):
        c, s = math.cos(yaw), math.sin(yaw)
        tot, n = 0.0, 0
        for pts, z in model:
            w = pts @ np.array([[c, s], [-s, c]]) + [x, y]
            uv, depth = geom.project(T, f, np.c_[w, np.full(len(w), z)])
            u, v = np.round(uv[:, 0]).astype(int), np.round(uv[:, 1]).astype(int)
            ok = (u >= 0) & (u < W) & (v >= 0) & (v < H) & (depth > 0)
            if ok.sum() < 0.8 * len(u):
                return 1e3
            tot += float(np.minimum(dist[v[ok], u[ok]], 8.0).sum()); n += int(ok.sum())
        return tot / max(n, 1)

    gx, gy = xy_guess
    best = (cost(gx, gy, flat_yaw), gx, gy, flat_yaw)
    for x in np.arange(gx - span, gx + span + 1e-9, 0.001):
        for y in np.arange(gy - span, gy + span + 1e-9, 0.001):
            c = cost(x, y, flat_yaw)
            if c < best[0]:
                best = (c, x, y, flat_yaw)
    for step, ystep in ((0.0005, math.radians(1.0)), (0.00025, math.radians(0.5))):
        improved = True
        while improved:
            improved = False
            _, bx, by, byaw = best
            for dx in (-step, 0, step):
                for dy in (-step, 0, step):
                    for dyaw in (0.0,):              # yaw stays the fixture fit's (refining it only adds noise)
                        c = cost(bx + dx, by + dy, byaw + dyaw)
                        if c < best[0] - 1e-6:
                            best, improved = (c, bx + dx, by + dy, byaw + dyaw), True
    c, x, y, yaw = best
    if abs(wrap60(yaw - flat_yaw)) > math.radians(4):
        yaw = flat_yaw
    return {"xy": [float(x), float(y)], "flat_yaw": float(yaw), "score": float(c),
            "shift": float(math.hypot(x - gx, y - gy))}


def pocket_det_seated(d: dict) -> bool:
    """Review (fallback.seated) for a hex pocket: the part seen at the pocket must be a flat nut showing its bore.
    A nut on edge (or a bolt) across the pocket shows no bore from above (fixture reps 2/4: an M30 on edge, 10 mm
    high, was counted filled and never retried)."""
    return d.get("hole", 0.0) >= 0.03
