"""Washer skills (deterministic, camera based), registered through ScriptedTray.SEAT_SKILLS.

Goals (the planner's {part, seat, kind="washer", on=...}):
- washer flat over a bore: seat bore_m16 / m24 / m30. The engine wants the washer flat on the block top, centred on
  the bore axis within 5 mm (M33 fits over all three bores, M20 over bore_m16).
- bolt through a washer into a bore: the washer goal comes first (handled here), the bolt goal {seat: bore, on: washer}
  is the hole skill's (`register` passes every non-washer goal to the skill it wraps).
- washer onto a standing bolt: seat None, on = the bolt's survey detection. The bolt stands on its head; the washer
  goes down over the shank (2-2.5 mm radial clearance) and rests on the head. `restack` turns the planner's
  "washer + bolt -> tray" reading of such an instruction into this goal.

Steps: [standing bolt: close-up over the tip, fit the bolt's silhouette ->] close-up over the washer, fit its ring ->
top-down grasp of the washer's rim near the table -> carry -> lower over the bore (or the bolt tip) -> open, retreat.
"""
from __future__ import annotations

import math
import os
import re

import cv2
import numpy as np

from ..safety import inside
from . import geom, ik, motion, perception_wide, planner
from .seat_refine import refine_seat
from .skill_pocket import _queue, _rgb, _to_survey, look_target, nearest_yaw, part_mask, plan_look, seat_pose, tool_yaw

TABLE_Z = -0.187
# kit washers: outer diameter, inner diameter, thickness (engine assets/fasteners/manifest.json)
WASHERS = {33: (0.060, 0.034, 0.005), 20: (0.037, 0.021, 0.003), 16: (0.030, 0.017, 0.003), 12: (0.024, 0.013, 0.0025)}
# kit bolts: shank length, head height, across flats, shank diameter
BOLTS = {16: (0.05, 0.010, 0.024, 0.016), 24: (0.07, 0.015, 0.036, 0.024), 30: (0.10, 0.0187, 0.046, 0.030)}
PAD_DROP = 0.131          # gripperframe -> bottom of the closed pads
PAD_CLEAR = 0.0008        # pads this far above the table when grasping a washer
LOOK_Z = 0.15
CARRY_Z = 0.15
RELEASE_GAP = 0.001       # washer bottom this far above the block top when we let go
RECOVERY_POCKET_OPEN = 0.36
RECOVERY_POCKET_PAD_DROP = 0.138
OVER_TIP = 0.008          # washer bottom this far below a standing bolt's tip when we let go
BOLT_LOOK_DIST = 0.22     # camera -> bolt tip
SEAT_LOOK_DIST, SEAT_PIXEL = 0.20, (320, 100)   # bore close-up (seat_refine's intended view)
MAX_SEAT_FIX = 0.008      # trust a measured bore centre this close to the fixture-fit prior
MIN_STACK_SEAT_FIX = 0.002
SMALL_WASHER_BOLT_CARRY_STEP = 0.008
# small washer onto a standing bolt: the joint carry (integrate14) beat the 8 mm cartesian carry locally (enforce,
# eval, s0-7): u14 3/8 vs 1/8, h18 6/8 vs 5/8, u15 7/8 both, 0 stops. RC_WASHER_BOLT_CART=1 restores the cartesian one
SMALL_WASHER_BOLT_CART = os.environ.get("RC_WASHER_BOLT_CART", "0") == "1"
SMALL_WASHER_PICK_ANGLES = (math.pi / 6, 0.0, -math.pi / 6)
HELD = (0.12, 0.92)
MAX_ATTEMPTS = 3
MAX_TRIES = 5             # parts looked at close up before giving up on finding the washer
CLOSE_STEPS, OPEN_STEPS, SETTLE = 16, 10, 6
ON_BOLT = re.compile(r"\bwashers?\b.*\b(onto|on to|on top of|over|on|down)\s+(?:the\s+|a\s+)?(?:standing\s+|upright\s+)?(bolt|screw)")


# ------------------------------------------------------------------ registry / planner glue
def register(skills: dict) -> dict:
    """SEAT_SKILLS with washer goals on the bores sent here (others to the skill already registered) and the
    washer-on-a-standing-bolt goal (seat None)."""
    out = dict(skills)
    for seat in ("bore_m16", "bore_m24", "bore_m30"):
        out[seat] = _wrap(skills.get(seat))
    out[None] = run
    return out


def _wrap(other):
    def skill(policy, goal, obs, joints):
        if goal.get("kind") == "washer":
            return run(policy, goal, obs, joints)
        if goal.get("on") == "washer":
            xy = _state(policy).seat_xy.get(goal["seat"])
            if xy is not None and math.dist(xy, seat_pose(policy.fixture, goal["seat"])[:2]) > MIN_STACK_SEAT_FIX:
                goal = {**goal, "washer_bore_xy": xy}
        return other(policy, goal, obs, joints) if other is not None else False
    return skill


def _ringness(d: dict) -> float:
    return d.get("hole", 0.0) - abs(d["length"] - d["width"]) / max(d["length"], 1e-3)


def _boltness(d: dict) -> float:
    return d["length"] / max(d["width"], 1e-3) + 10.0 * d["length"] - 3.0 * d.get("hole", 0.0)


def _bolt_candidate(d: dict) -> bool:
    return (0.028 < d["length"] < 0.18 and 0.010 < d["width"] < 0.065
            and d["length"] > 1.5 * d["width"] and d.get("hole", 0.0) < 0.1)


def _standing_candidate(d: dict) -> bool:
    return (not _washer_candidate(d, (20, 33)) and 0.014 < d["width"] < 0.065 and d["length"] < 0.10)


def _washer_candidate(d: dict, sizes) -> bool:
    return (not d.get("cut") and d.get("hole", 0.0) > 0.14 and
            any(abs(d["length"] - WASHERS[s][0]) < 0.010 and abs(d["width"] - WASHERS[s][0]) < 0.010
                for s in sizes))


def _prefer_spawn(dets):
    in_spawn = [d for d in dets if planner._in_spawn(d["xy"])]
    return [d for d in in_spawn if not perception_wide.near_pads(d)] or in_spawn or dets


def _same(a, b) -> bool:
    return a is not None and b is not None and math.hypot(a["xy"][0] - b["xy"][0], a["xy"][1] - b["xy"][1]) < 0.02


def restack(text: str, goals: list[dict], dets=()) -> list[dict]:
    """Washer goals carry the other survey detections (`alts`: tried when the close-up shows no washer). "Drop the
    washer onto the (standing) bolt" - the planner reads washer + bolt -> tray, or misses the washer - becomes the
    stacked goal {washer, seat None, on: bolt}; never a tray goal for that bolt (moving it fails the task)."""
    t = (text or "").lower()
    dets = list(dets or ())
    stack = next((g for g in goals if g.get("kind") == "washer" and g.get("seat") is None
                  and isinstance(g.get("on"), dict)), None)
    if (stack is None or not planner._in_spawn(stack["on"]["xy"])) and ON_BOLT.search(t) and not re.search(
            r"\b(tray|hole|bore|pocket|fixture)\b", t):
        w = next((g["part"] for g in goals if g.get("kind") == "washer"), None)
        b = next((g["part"] for g in goals if g.get("kind") == "bolt"
                  and planner._in_spawn(g["part"]["xy"]) and not g["part"].get("cut")
                  and _bolt_candidate(g["part"])), None)
        if b is None:
            b = max(_prefer_spawn([d for d in dets if not _same(d, w)
                                   and (_bolt_candidate(d) or _standing_candidate(d))]),
                    key=_boltness, default=None)
        if b is None:
            return []
        rest = [d for d in dets if not _same(d, b) and math.hypot(d["xy"][0] - b["xy"][0], d["xy"][1] - b["xy"][1]) > 0.04]
        rings = [d for d in rest if _washer_candidate(d, (20, 33))]
        if w is None or not _washer_candidate(w, (20, 33)) or _same(w, b):
            w = max(rings, key=_ringness, default=w)
        if w is not None and (not 0.027 <= w["length"] < 0.075 or w["width"] < 0.5 * w["length"]
                              or math.dist(w["xy"], b["xy"]) < 0.04):
            w = None
        if w is None:
            return []
        stack = {"part": w, "seat": None, "kind": "washer", "size": 33, "on": b}
        goals = [stack]
    out = []
    for g in goals:
        if g.get("kind") == "washer":
            taken = [h["part"] for h in goals if h is not g]
            base = g["on"] if g is stack else None
            if base is not None and g["part"].get("merged") and not _bolt_candidate(base):
                fragments = [d for d in dets if _same(d, g["part"]) and _bolt_candidate(d) and not d.get("cut")]
                if fragments:
                    base = max(fragments, key=_boltness)
                    g = {**g, "on": base, "base": base}
            # parts of the other goals last: the planner may have swapped the washer and the bolt
            g = {**g, "alts": sorted((d for d in dets if not _same(d, g["part"]) and not _same(d, base)),
                                     key=lambda d: (not any(_same(d, x) for x in taken), _ringness(d)), reverse=True)}
            if base is not None:
                g["bolt_alts"] = _standing_candidates(g)
        out.append(g)
    return out


def _standing_candidates(goal):
    return sorted((d for d in goal["alts"] if (_standing_candidate(d) or _bolt_candidate(d))
                   and math.dist(d["xy"], goal["part"]["xy"]) > 0.04),
                  key=lambda d: (planner._in_spawn(d["xy"]), _bolt_candidate(d) and not d.get("cut"),
                                 not perception_wide.near_pads(d),
                                 not d.get("cut"), d["width"]), reverse=True)


# ------------------------------------------------------------------ perception
def _components(rgb, recovery=False):
    from .perception import _robot_mask
    if recovery:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        m = ((hsv[:, :, 1] < 75) & (hsv[:, :, 2] > 125) & ~_robot_mask()).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    else:
        m = part_mask(rgb, _robot_mask())
    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, 8)
    return lab, [(k, cent[k]) for k in range(1, n) if stats[k, cv2.CC_STAT_AREA] >= 150]


def measure_ring(rgb, joints, xy_guess, sizes=WASHERS, *, surface_z=TABLE_Z, radius=0.04, recovery=False):
    """Centre (base xy) and size of a flat washer near xy_guess projected onto its support plane."""
    T, f = geom.wrist_camera(joints), geom.focal("wrist")
    lab, blobs = _components(rgb, recovery)
    rings = []
    for k, _ in blobs:
        blob = (lab == k).astype(np.uint8)
        contours, tree = cv2.findContours(blob, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        for inner, outer in enumerate(tree[0, :, 3]):
            if outer < 0:
                continue
            rims = [contours[index].reshape(-1, 2) + .5 for index in (outer, inner)]
            for size in sizes:
                diameter, bore, thick = WASHERS[size]
                a, b = [geom.to_plane(T, f, rim, surface_z + thick)[:, :2].astype(np.float32) for rim in rims]
                od, id_ = (2 * math.sqrt(cv2.contourArea(c) / math.pi) for c in (a, b))
                if abs(od - diameter) > .004 or abs(id_ - bore) > .004:
                    continue
                c, (u, v), _ = cv2.minAreaRect(a)
                ch = cv2.minAreaRect(b)[0]
                off = math.dist(c, xy_guess)
                aspect = max(u, v) / min(u, v)
                if aspect < 1.2 and math.dist(c, ch) < .003 and off < radius:
                    ring = {"xy": [float(x) for x in c], "od": od, "size": size, "off": off}
                    if recovery:
                        ring["fit"] = abs(od - diameter) + abs(id_ - bore)
                    rings.append(ring)
    return min(rings, key=lambda m: m["off"], default=None)


def _bolt_mask(T, f, x, y, bolt, shape):
    L, hh, af, d = bolt
    a = np.linspace(0, 2 * math.pi, 24, endpoint=False)
    m = np.zeros(shape, np.uint8)
    for r, z0, z1 in ((0.5 * d, TABLE_Z + hh, TABLE_Z + hh + L), (0.5 * af * 1.07, TABLE_Z, TABLE_Z + hh)):
        ring = np.c_[x + r * np.cos(a), y + r * np.sin(a)]
        pts = np.concatenate([np.c_[ring, np.full(24, z0)], np.c_[ring, np.full(24, z1)]])
        uv, _ = geom.project(T, f, pts)
        cv2.fillConvexPoly(m, cv2.convexHull(uv.astype(np.float32)).astype(np.int32), 1)
    return m.astype(bool)


def measure_standing_bolt(rgb, joints, xy_guess, bolt):
    """Axis xy of a bolt standing on its head: fit its projected silhouette (shank + head) to the close-up."""
    T, f = geom.wrist_camera(joints), geom.focal("wrist")
    tip = TABLE_Z + bolt[1] + bolt[0]
    uv0, _ = geom.project(T, f, np.array([[xy_guess[0], xy_guess[1], 0.5 * (TABLE_Z + tip)]]))
    lab, blobs = _components(rgb)
    if not blobs:
        return None
    k, _ = min(blobs, key=lambda b: math.dist(b[1], uv0[0]))
    blob = (lab == k).astype(np.uint8)
    cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(blob, cnts, -1, 1, -1)
    obs = blob.astype(bool)

    def score(x, y):
        mm = _bolt_mask(T, f, x, y, bolt, obs.shape)
        return float((mm & obs).sum()) / (float((mm | obs).sum()) or 1.0)

    ys, xs = np.where(obs)
    c = geom.to_plane(T, f, np.array([[xs.mean(), ys.mean()]], float), 0.5 * (TABLE_Z + tip))[0, :2]
    cur, cs = (float(c[0]), float(c[1])), score(*c)
    for span, step in ((0.02, 0.004), (0.004, 0.001), (0.001, 0.0005)):
        improved = True
        while improved:
            improved = False
            for x in np.arange(cur[0] - span, cur[0] + span + 1e-9, step):
                for y in np.arange(cur[1] - span, cur[1] + span + 1e-9, step):
                    s = score(x, y)
                    if s > cs + 1e-6:
                        cs, cur, improved = s, (float(x), float(y)), True
    return {"xy": list(cur), "iou": cs}


# ------------------------------------------------------------------ plans: lists of (absolute joint target, gripper)
def _steps(qs, g):
    return [(np.asarray(q, float), float(g)) for q in qs]


def _hold(steps, n, g=None):
    q, g0 = steps[-1]
    return [(q, g0 if g is None else g)] * n


def grasp_z(size: int) -> float:
    """Gripperframe height that holds a flat washer by its rim: pads just above the table."""
    thick = WASHERS[size][2]
    return TABLE_Z + PAD_DROP + max(PAD_CLEAR, thick - 0.003)


def plan_pick(q0, xy, size: int, retry: int = 0, *, yaw_offset=0.0, pocket=None):
    opening = 1.0
    z = grasp_z(size)
    yaw = tool_yaw(q0) + yaw_offset
    if pocket is not None:
        flat_yaw, floor_z = pocket
        yaw = nearest_yaw(flat_yaw, yaw)
        opening = RECOVERY_POCKET_OPEN
        z = floor_z + RECOVERY_POCKET_PAD_DROP
    elif size <= 20:
        yaw += SMALL_WASHER_PICK_ANGLES[retry]
    R = ik.rot_topdown(yaw)
    a = motion.move_to(q0, [xy[0], xy[1], LOOK_Z], R)
    if a is None:
        return None
    b = motion.cart_path(a[-1], [xy[0], xy[1], z], R)
    if b is None:
        return None
    out = _steps(a, opening) + _steps(b, opening)
    out += _hold(out, SETTLE) + _hold(out, CLOSE_STEPS, 0.0)
    c = motion.cart_path(out[-1][0], [xy[0], xy[1], z + 0.03], R)
    if c is None:
        return None
    return out + _steps(c, 0.0) + _hold(out + _steps(c, 0.0), 3)


def plan_place(q0, xy, bottom_z: float, size: int, slow: float = 0.003, *, on_bolt: bool = False):
    """Return separate carry and release paths so the skill can confirm the grip before descending."""
    ty = tool_yaw(q0)
    R = ik.rot_topdown(ty)
    below = grasp_z(size) - TABLE_Z             # gripperframe above the washer bottom while held
    z_rel = bottom_z + below
    p = geom.gripperframe(q0)[:3, 3]
    up = motion.cart_path(np.asarray(q0, float), [p[0], p[1], CARRY_Z], R)
    if up is None:
        return None
    q = up[-1] if up else q0
    dest = [*xy, CARRY_Z]
    if size <= 20 and on_bolt and SMALL_WASHER_BOLT_CART:
        cross = motion.cart_path(q, dest, R, step=SMALL_WASHER_BOLT_CARRY_STEP)
        if cross is not None and not all(inside(p) for p in cross):
            return None
    else:
        cross = motion.move_to(q, dest, R)
        if size <= 20 and cross is not None and not all(inside(p) for p in cross):
            cross = motion.cart_path(q, dest, R, step=0.003)
    if cross is None:
        return None
    carry = _steps(up + cross, 0.0)
    q = carry[-1][0] if carry else q0
    out = []
    for z, step in ((z_rel + 0.03, None), (z_rel, slow)):
        seg = motion.cart_path(q, [*xy, z], R, step=step)
        if seg is None:
            return None
        if seg:
            q = seg[-1]
        out += _steps(seg, 0.0)
    out += _hold(out, SETTLE) + _hold(out, OPEN_STEPS, 1.0)
    r = motion.cart_path(out[-1][0], [xy[0], xy[1], CARRY_Z], R)
    if r is not None:
        out += _steps(r, 1.0)
    return carry, out


def plan_bolt_look(q0, xy, bolt):
    tip = TABLE_Z + bolt[1] + bolt[0]
    p, R = look_target(xy, tool_yaw(q0), tip, dist=BOLT_LOOK_DIST)
    a = motion.move_to(q0, p, R)
    if not a or not all(inside(q) for q in a):
        return None
    out = _steps(a, 1.0)
    return out + _hold(out, 6)


# ------------------------------------------------------------------ the skill (policy.phase = "skill")
class _State:
    def __init__(self, episode):
        self.episode, self.attempts = episode, 0
        self.goal, self.washer, self.bolt, self.bolt_xy, self.look_q, self.size = None, None, None, None, None, 33
        self.alts, self.tried, self.bases = [], [], []
        self.seat_xy = {}
        self.seat_looks = 0
        self.release = []
        self.carry_grip = None
        self.recovery_tried = False
        self.recovery_views = []
        self.fixture_pick = False


def _state(policy) -> _State:
    st = getattr(policy, "_washer_state", None)
    if st is None or st.episode != policy.episode:
        st = policy._washer_state = _State(policy.episode)
    return st


def _bolt_size(det, text: str = "") -> int:
    m = re.search(r"\bm(16|24|30)\b", text or "")
    if m:
        return int(m.group(1))
    L = det.get("length", 0.0)
    return 16 if L < 0.035 else 24 if L < 0.05 else 30


def run(policy, goal: dict, obs, joints):
    """Start the washer skill for goal = {part: washer detection, seat: bore_mXX | None, kind: washer, on: ...}."""
    st = _state(policy)
    if st.attempts >= MAX_ATTEMPTS:
        policy._say("washer: out of attempts"); policy.phase = "done"; return None
    st.goal, st.washer = goal, dict(goal["part"])
    st.alts, st.tried = [d for d in goal.get("alts", ()) if not any(_same(d, t) for t in st.tried)], []
    if goal.get("seat") is None:
        on = goal.get("on")
        if not isinstance(on, dict):
            return False
        if st.bolt_xy is None or math.hypot(on["xy"][0] - st.bolt["survey"][0], on["xy"][1] - st.bolt["survey"][1]) > 0.05:
            st.bolt_xy = None
            st.bases = [on, *goal.get("bolt_alts", ())[:MAX_TRIES - 1]]
            return _next_bolt(policy, obs)
    elif goal["seat"] not in st.seat_xy:
        st.seat_looks = 0
        return _look_seat(policy, goal["seat"])
    return _look_washer(policy)


def _look_seat(policy, seat):
    st = _state(policy)
    sx, sy, _yaw, top_z, _floor = seat_pose(policy.fixture, seat)
    yaw = tool_yaw(policy._last_q()) + st.seat_looks * math.pi / 2
    p, R = look_target([sx, sy], yaw, top_z, dist=SEAT_LOOK_DIST, pixel=SEAT_PIXEL)
    a = motion.move_to(policy._last_q(), p, R)
    if a is None:
        st.seat_xy[seat] = [sx, sy]
        return _look_washer(policy)
    steps = _steps(a, 1.0)
    steps += _hold(steps, 6)
    _queue(policy, steps)
    st.look_q = steps[-1][0]
    policy.skill, policy.phase = _measure_seat, "skill"
    return None


def _measure_seat(policy, obs, joints):
    st = _state(policy)
    st.waits = getattr(st, "waits", 0) + 1
    if np.abs(np.asarray(joints) - st.look_q).max() > (0.002 if st.waits < 12 else 0.01):   # fully settled view
        policy._hold(3); return
    st.waits = 0
    seat = st.goal["seat"]
    sx, sy, *_ = seat_pose(policy.fixture, seat)
    try:
        m = refine_seat(_rgb(obs), joints, seat, tuple(policy.fixture))
    except Exception:       # the measurement must never stop the skill
        m = None
    ok = m is not None and math.hypot(m[0] - sx, m[1] - sy) < MAX_SEAT_FIX
    st.seat_xy[seat] = [float(m[0]), float(m[1])] if ok else [sx, sy]
    policy._say(f"washer: {seat} close-up {None if m is None else [round(float(v), 4) for v in m[:2]]} "
                f"(fixture fit {[round(sx, 4), round(sy, 4)]}){'' if ok else ' - using the fit'}")
    if not ok and st.seat_looks == 0:
        st.seat_looks += 1
        if _look_seat(policy, seat) is False:
            policy.phase = "done"
        return
    if _look_washer(policy) is False:
        policy.phase = "done"


def _look_bolt(policy, xy):
    st = _state(policy)
    steps = plan_bolt_look(policy._last_q(), xy, BOLTS[st.bolt["size"]])
    policy._say(f"washer: standing M{st.bolt['size']} bolt at {[round(v, 3) for v in xy]}; look "
                f"{None if steps is None else len(steps)} steps")
    if steps is None:
        return False
    _queue(policy, steps)
    st.look_q, st.bolt["guess"] = steps[-1][0], xy
    policy.skill, policy.phase = _measure_bolt, "skill"
    return None


def _next_bolt(policy, obs):
    st = _state(policy)
    while st.bases:
        candidate = st.bases.pop(0)
        xy = list(candidate["xy"])
        st.bolt = {"size": _bolt_size(candidate, (obs.get("instruction") or "").lower()),
                   "survey": xy, "looks": 0}
        if _look_bolt(policy, xy) is not False:
            return None
    return False


def _measure_bolt(policy, obs, joints):
    st = _state(policy)
    if np.abs(np.asarray(joints) - st.look_q).max() > 0.01:
        policy._hold(3); return
    fits = {s_: measure_standing_bolt(_rgb(obs), joints, st.bolt["guess"], BOLTS[s_]) for s_ in BOLTS}
    fits = {s_: m_ for s_, m_ in fits.items() if m_ is not None}
    m = None
    if fits:
        st.bolt["size"] = max(fits, key=lambda s_: fits[s_]["iou"])
        m = fits[st.bolt["size"]]
    st.bolt["looks"] += 1
    policy._say(f"washer: bolt close-up {m and {k: (round(v, 4) if isinstance(v, float) else [round(u, 4) for u in v]) for k, v in m.items()}}")
    if m is None or m["iou"] < 0.6:
        policy._say("washer: lost the bolt")
        if _next_bolt(policy, obs) is False:
            policy.phase = "done"
        return
    moved = math.hypot(m["xy"][0] - st.bolt["guess"][0], m["xy"][1] - st.bolt["guess"][1])
    if moved > 0.01 and st.bolt["looks"] < 3:            # far off the guess: look again from straight above it
        if _look_bolt(policy, m["xy"]) is False and _next_bolt(policy, obs) is False:
            policy.phase = "done"
        return
    st.bolt_xy = m["xy"]
    if _look_washer(policy) is False:
        policy.phase = "done"


def _fits(st) -> set:
    """Washer sizes the goal accepts: M33 over every bore, M20 over bore_m16 too; over a bolt, shank clearance."""
    seat = st.goal.get("seat")
    if seat is None:
        return {33} if st.bolt is None or st.bolt["size"] > 16 else {20, 33}
    return {20, 33} if seat == "bore_m16" else {33}


def _look_washer(policy):
    st = _state(policy)
    xy = st.washer["xy"]
    steps = plan_look(policy._last_q(), xy)
    policy._say(f"washer: at {[round(v, 3) for v in xy]} -> {st.goal.get('seat') or 'standing bolt'}; look "
                f"{None if steps is None else len(steps)} steps")
    if steps is None:
        return False
    _queue(policy, steps)
    st.look_q = steps[-1][0]
    policy.skill, policy.phase = _measure_and_pick, "skill"
    return None


def _seen_here(obs, joints, st) -> list[dict]:
    """Washer-sized parts in this close-up that the survey missed (near the arm's shadow / the image edge)."""
    from .perception import detect_parts
    try:
        dets = detect_parts(_rgb(obs), joints, local=True)
    except Exception:
        return []
    old = st.tried + st.alts + [st.washer]
    lo = min(WASHERS[s][0] for s in _fits(st)) - 0.012
    new = [d for d in dets if lo < d["length"] < 0.075 and not any(_same(d, o) for o in old)]
    return sorted(new, key=_ringness, reverse=True)


def _measure_and_pick(policy, obs, joints):
    st = _state(policy)
    if np.abs(np.asarray(joints) - st.look_q).max() > 0.01:
        policy._hold(3); return
    m = measure_ring(_rgb(obs), joints, st.washer["xy"], _fits(st))
    policy._say(f"washer: close-up {m and {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}}")
    if m is None and len(st.tried) < MAX_TRIES:
        st.alts = _seen_here(obs, joints, st) + st.alts
    while m is None and st.alts and len(st.tried) < MAX_TRIES:
        st.tried.append(st.washer)
        st.washer = dict(st.alts.pop(0))
        policy._say("washer: not the washer close up; trying the next part")
        if _look_washer(policy) is not False:
            return
    if m is None:
        policy._say("washer: no matching washer close up; holding"); policy.phase = "done"; return
    st.washer["xy"], st.size = m["xy"], m["size"]
    steps = plan_pick(policy._last_q(), st.washer["xy"], st.size, st.attempts)
    if steps is None:
        policy._say("washer: no pick plan"); policy.phase = "done"; return
    _queue(policy, steps)
    st.attempts += 1
    policy.skill = _check_and_place


def _check_and_place(policy, obs, joints):
    st = _state(policy)
    fixture_pick, st.fixture_pick = st.fixture_pick, False
    grip = float(obs["proprio"]["gripper"])
    if not HELD[0] < grip < HELD[1]:
        policy._say(f"washer: grasp missed (gripper {grip:.2f}); attempt {st.attempts}/{MAX_ATTEMPTS}")
        if not fixture_pick and st.attempts < MAX_ATTEMPTS and _look_washer(policy) is not False:
            return
        _to_survey(policy, "survey" if st.attempts < MAX_ATTEMPTS else "done")
        return
    seat = st.goal.get("seat")
    if seat is None:
        L, hh, _af, _d = BOLTS[st.bolt["size"]]
        xy, bottom = st.bolt_xy, TABLE_Z + hh + L - OVER_TIP
    else:
        sx, sy, _yaw, top_z, _floor = seat_pose(policy.fixture, seat)
        xy, bottom = st.seat_xy.get(seat, [sx, sy]), top_z + RELEASE_GAP
    paths = plan_place(policy._last_q(), xy, bottom, st.size, on_bolt=seat is None)
    policy._say(f"washer: holding M{st.size} (gripper {grip:.2f}); place at {[round(v, 4) for v in xy]} "
                f"bottom {bottom:.3f}: {None if paths is None else sum(map(len, paths))} steps")
    if paths is None:
        policy.phase = "done"; return
    carry, release = paths
    if seat is None or st.size <= 20:
        st.release = release
        st.carry_grip = grip
        _queue(policy, carry)
        policy.skill = _release
    else:
        _queue(policy, carry + release)
        policy.skill = _finish


def _release(policy, obs, joints):
    st = _state(policy)
    grip = float(obs["proprio"]["gripper"])
    if not HELD[0] < grip < HELD[1] or grip < st.carry_grip - 0.05:
        policy._say("washer: grip lost during carry; not descending")
        if (grip < HELD[0] and st.goal is not None and st.size <= 20
                and st.attempts < MAX_ATTEMPTS and not st.recovery_tried):
            st.recovery_tried = True
            start = np.asarray(st.washer["xy"])
            center = np.asarray(policy.fixture[:2])
            direction = start - center
            edge = center + direction * (0.10 / max(0.10, np.linalg.norm(direction)))
            top = seat_pose(policy.fixture, "bore_m16")[3]
            floors = tuple(seat_pose(policy.fixture, seat)[4] for seat in ("hex_m24", "hex_m30", "hex_m36"))
            fixture_view = (edge, (top, *floors), 0.13)
            table_view = (start, (TABLE_Z,), 0.065)
            st.recovery_views = [table_view, fixture_view] if st.goal.get("seat") is None else [fixture_view, table_view]
            if _look_for_drop(policy):
                return
        _to_survey(policy, "survey" if st.attempts < MAX_ATTEMPTS else "done")
        return
    _queue(policy, st.release)
    policy.skill = _finish


def _look_for_drop(policy):
    st = _state(policy)
    q0 = policy._last_q()
    while st.recovery_views:
        xy, planes, radius = st.recovery_views.pop(0)
        for turn in (0.0, math.pi / 2, -math.pi / 2):
            p, R = look_target(xy, tool_yaw(q0) + turn, planes[0], dist=0.27, pixel=(320, 115))
            path = motion.move_to(q0, p, R)
            if path and all(inside(q) for q in path):
                steps = _steps(path, 1.0)
                _queue(policy, steps + _hold(steps, 18 if planes[0] != TABLE_Z else 6))
                st.recovery_view = xy, planes, radius
                policy.skill = _reacquire_drop
                return True
    return False


def _reacquire_drop(policy, obs, joints):
    st = _state(policy)
    xy, planes, radius = st.recovery_view
    rgb = _rgb(obs)
    matches = [(m, z) for z in planes if (m := measure_ring(
        rgb, joints, xy, (st.size,), surface_z=z, radius=radius, recovery=z != TABLE_Z)) is not None]
    if matches:
        m, z = min(matches, key=lambda item: (item[0].get("fit", 0.0), item[0]["off"]))
        pocket = None
        if z != TABLE_Z:
            for name in ("hex_m24", "hex_m30", "hex_m36"):
                x, y, yaw, _, floor = seat_pose(policy.fixture, name)
                if abs(z - floor) <= 0.004 and math.dist((x, y), m["xy"]) <= 0.007:
                    pocket = (yaw, floor)
                    break
        steps = None if z != TABLE_Z and pocket is None else plan_pick(
            policy._last_q(), m["xy"], st.size, st.attempts, yaw_offset=math.pi / 2, pocket=pocket)
        if steps and all(inside(q) for q, _ in steps):
            policy._say(f"washer: reacquired lost washer at {np.round(m['xy'], 4).tolist()} on plane {z:.3f}")
            if pocket is None:
                st.washer["xy"] = m["xy"]
            st.fixture_pick = pocket is not None
            _queue(policy, steps)
            st.attempts += 1
            policy.skill = _check_and_place
            return
    policy._say(f"washer: lost-grip search at {np.round(xy, 4).tolist()} found no safe pick")
    if not _look_for_drop(policy):
        _to_survey(policy)


def _finish(policy, obs, joints):
    if getattr(policy, "n_goals", None):
        policy.placed += 1
        _to_survey(policy)
    else:
        policy.phase = "done"
