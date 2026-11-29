"""Partial-credit fallback: when no skill applies or a skill gave up, carry each part the instruction names to the
seat that best matches it (tray, hole or hex pocket) and let go just above it.

An unfinished repetition still pays for progress toward each goal's seat (score.py `doneness_point`), but a decoy in a
seat zeroes the attempt. So the fallback only touches a part it can tie to a named part without guessing: the one
detection of the named kind, or the clear winner for a size / "smaller" / "larger" / "nearer the X" qualifier.
Anything ambiguous is left alone. Releases over the fixture happen above its top face, so a lying part ends up on or
over its seat and never pushes a part into a seat it does not belong in.
"""
from __future__ import annotations

import math
import re

import numpy as np

from . import geom, ik, motion, perception

FIXTURE_RELEASE_Z = 0.085   # gripperframe height over a hole / pocket: the held part's bottom ~1.5 cm over the fixture top
MIN_STEPS_LEFT = 260        # a pick, carry and release needs ~200 steps; don't start one that can't finish
MAX_TRIES = 2               # grasp attempts per named part
RETRY_UNTIL = 950           # last step a retry may start: a 150-250 step skill attempt ends by ~1100
MAX_ROUNDS = 8              # re-survey / re-plan / retry rounds per episode
SEATED = 0.25               # changed fraction at a seat vs the first survey view: a part arrived there
SEAT_R = {"tray": 0.06}     # seat check radius (m); holes / pockets 0.018
SEAT_DET = 0.02             # a hole / pocket counts as filled only with a detected part this close to its centre


def seen_xy(joints, p3):
    """Where perception.detect_parts (table-plane projection) reports a part at base-frame point p3."""
    c = geom.wrist_camera(joints)[:3, 3]
    z0 = perception.TABLE_Z + 0.01
    t = (c[2] - z0) / (c[2] - p3[2])
    return (c[0] + t * (p3[0] - c[0]), c[1] + t * (p3[1] - c[1]))
SIZE_TOL = 0.2              # a named size matches a detection within 20 % of the part's footprint
SEAT_TOL = 0.15             # an unnamed size: the measured footprint is within 15 % of the seat's part
GAP = 0.15                  # "smaller" / "larger": the winner is at least 15 % apart from the runner-up
NEAR_GAP = 0.02             # "nearer" / "farther": at least 2 cm apart
REFIND = 0.06            # a missed grasp's part is re-found within this of where it was (m)
LEAVE_NEAR = 0.10           # a part this close to its seat was brought there by a skill: re-grasping it risks the progress

# Footprint seen from above (perception "length"): bolt head + shank, nut across corners, washer outer diameter (m).
LENGTH = {"bolt": {16: 0.060, 24: 0.085, 30: 0.119},
          "nut": {12: 0.021, 16: 0.027, 20: 0.034, 24: 0.042, 30: 0.053, 36: 0.064},
          "washer": {12: 0.024, 16: 0.030, 20: 0.037, 33: 0.060}}
_KIND = re.compile(r"\b(washers?|nuts?|bolts?|screws?)\b")
_DEST = (("tray", "tray"), ("hole", "hole"), ("bore", "hole"), ("opening", "hole"),
         ("pocket", "pocket"), ("recess", "pocket"), ("socket", "pocket"), ("hex", "pocket"))
_LANDMARK = re.compile(r"\b(nearer|nearest|closer|closest|farther|further|farthest|furthest) (to )?the (tray|fixture)\b")
_NOT = re.compile(r"\b(not|leave|except|without|don't|do not|avoid)\b")


def parse(text: str) -> list[dict]:
    """The parts the instruction asks to move, in order: kind, size (M number), qualifier and destination."""
    text = (text or "").lower()
    landmarks = [(m.start(), m.end(), m.group(1), m.group(3)) for m in _LANDMARK.finditer(text)]
    plain = _LANDMARK.sub(lambda m: " " * len(m.group(0)), text)           # a landmark is not a destination
    dests = sorted((m.start(), d) for w, d in _DEST for m in re.finditer(rf"\b{w}", plain))
    mentions = list(_KIND.finditer(text))
    jobs = []
    for i, m in enumerate(mentions):
        kind = {"washer": "washer", "nut": "nut", "bolt": "bolt", "screw": "bolt"}[m.group(1).rstrip("s")]
        lo = mentions[i - 1].end() if i else 0
        hi = mentions[i + 1].start() if i + 1 < len(mentions) else len(text)
        before, after = text[max(lo, m.start() - 40):m.start()], text[m.end():min(hi, m.end() + 30)]
        if _NOT.search(before[-20:]):
            continue
        size = re.search(r"\bm(\d{2})\b", before[-12:] + " " + after[:8])
        qual = None
        if re.search(r"\b(smaller|smallest|shorter|shortest|small)\b", before):
            qual = "small"
        elif re.search(r"\b(larger|largest|longer|longest|bigger|biggest|large)\b", before):
            qual = "large"
        for s, e, word, mark in landmarks:
            if m.end() <= s <= m.end() + 3:
                qual = ("near:" if word.startswith(("near", "clos")) else "far:") + mark
        dest = next((d for p, d in dests if p > m.start()), None) or next((d for p, d in reversed(dests) if p < m.start()), None)
        job = {"kind": kind, "size": int(size.group(1)) if size else None, "qual": qual, "dest": dest}
        if job not in jobs:
            jobs.append(job)
    return jobs


def _pool(dets, kind):
    from .policy import _is_bolt, _is_nut, _is_ring
    test = {"bolt": _is_bolt, "nut": _is_nut, "washer": _is_ring}[kind]
    others = [t for k, t in (("bolt", _is_bolt), ("nut", _is_nut), ("washer", _is_ring)) if k != kind]
    return [d for d in dets if test(d) and not any(t(d) for t in others)]


def pick(dets, job, anchors) -> dict | None:
    """The detection that is unambiguously the named part, or None."""
    pool = _pool(dets, job["kind"])
    if job["size"] is not None:
        want = LENGTH[job["kind"]].get(job["size"])
        if want is None:
            return None
        pool = [d for d in pool if abs(d["length"] - want) <= SIZE_TOL * want]
        if job["qual"] is None:
            return pool[0] if len(pool) == 1 else None
    q = job["qual"]
    if q is None:
        return pool[0] if len(pool) == 1 else None
    if len(pool) < 2:                     # "the smaller bolt" with one bolt in view: the other may be hidden
        return None
    if q in ("small", "large"):
        ranked = sorted(pool, key=lambda d: d["length"], reverse=q == "large")
        a, b = ranked[0]["length"], ranked[1]["length"]
        return ranked[0] if abs(a - b) >= GAP * max(a, b) else None
    where = anchors.get(q.split(":")[1])
    if where is None:
        return None
    ranked = sorted(pool, key=lambda d: math.hypot(d["xy"][0] - where[0], d["xy"][1] - where[1]), reverse=q.startswith("far"))
    da, db = (math.hypot(d["xy"][0] - where[0], d["xy"][1] - where[1]) for d in ranked[:2])
    return ranked[0] if abs(da - db) >= NEAR_GAP else None


def seat_for(job, det) -> str:
    """The seat id the named part belongs in: the tray, or the hole / pocket for its named or measured size. When the
    measured footprint is no clear match (an on-edge or half-hidden part), the smallest seat of that kind: still
    progress toward the right one, and a part that belongs elsewhere cannot drop into it (a wrong seat voids progress)."""
    dest = job["dest"] or {"bolt": "hole", "nut": "pocket", "washer": "tray"}[job["kind"]]
    if dest == "tray":
        return "tray"
    seats = geom.G()["seats_in_fixture_frame"]
    kind = "hole_vertical" if dest == "hole" else "hex_pocket"
    by_size = {int(re.sub(r"\D", "", s)): s for s, v in seats.items() if v["kind"] == kind}
    if job["size"] is not None:
        return by_size[min(by_size, key=lambda n: abs(n - job["size"]))]
    table = LENGTH[job["kind"]]
    size = min((n for n in by_size if n in table), key=lambda n: abs(table[n] - det["length"]))
    return by_size[size if abs(det["length"] - table[size]) <= SEAT_TOL * table[size] else min(by_size)]


def seat_xy(fixture, seat: str):
    fx, fy, fyaw = fixture
    lx, ly = geom.G()["seats_in_fixture_frame"][seat]["local_xy"]
    c, s = math.cos(fyaw), math.sin(fyaw)
    return fx + c * lx - s * ly, fy + s * lx + c * ly


# ---------------------------------------------------------------- the phases, driven by policy.ScriptedTray
def engage(p, obs, joints, goal=None) -> None:
    """Called at the survey pose when no skill applies or a skill gave up: start carrying the next named part. With a
    planner goal (a seat without a skill), carry that goal's part to that seat instead of re-reading the instruction."""
    from .policy import _rgb
    fb = _fb(p, obs)
    if goal is not None:
        _engage_goal(p, obs, joints, goal); return
    if p.fixture is None or int(obs.get("step") or 0) > 1200 - MIN_STEPS_LEFT:
        p.phase = "done"; return
    dets = perception.detect_parts(_rgb(obs["images"]["wrist"]), joints)
    anchors = {"tray": seat_xy(p.fixture, "tray"), "fixture": p.fixture[:2]}
    while fb["jobs"]:
        job = fb["jobs"][0]
        det = pick(dets, job, anchors)
        if det is not None and _stays(p, det):
            p._say(f"fallback: {job['kind']} at {np.round(det['xy'], 3).tolist()} does not move in the goal images; skipping")
            det = None
        if det is not None and fb["tries"] < MAX_TRIES:
            seat = seat_for(job, det)
            if not _may_carry(p, det, seat):
                fb["jobs"].pop(0); fb["tries"] = 0
                continue
            p.target, fb["seat"] = det, seat
            if math.dist(det["xy"], seat_xy(p.fixture, seat)) < LEAVE_NEAR:
                p._say(f"fallback: {job['kind']} at {np.round(det['xy'], 3).tolist()} is already by {seat}; leaving it")
            elif p._plan_pick(joints):
                fb["tries"] += 1
                p._say(f"fallback: {job['kind']} at {np.round(det['xy'], 3).tolist()} size {det['length']:.3f}x{det['width']:.3f} "
                       f"-> {fb['seat']} (try {fb['tries']})")
                p.phase = "fb_check"; return
        else:
            p._say(f"fallback: skip {job} ({'ambiguous / not seen' if det is None else 'no plan'})")
        fb["jobs"].pop(0); fb["tries"] = 0
    p.phase = "done"


def _fb(p, obs) -> dict:
    if getattr(p, "fb", None) is None:
        p.fb = {"jobs": parse(obs.get("instruction") or ""), "tries": 0, "rounds": 0}
        p._say(f"fallback: named parts {p.fb['jobs']}")
    return p.fb


# ---------------------------------------------------------------- never give up: check the seats, retry
def watch(p, obs) -> None:
    """At the first survey pose: keep the wrist view as the reference for the seat check."""
    from .policy import _rgb
    fb = _fb(p, obs)
    if fb.get("ref") is None:
        fb["ref"] = _rgb(obs["images"]["wrist"])


def _cap_tries(p, n) -> None:
    """Leave the skills (hole, pocket) and the tray grasp n tries before they give up and come back to review."""
    from . import skill_hole, skill_pocket
    from .policy import MAX_ATTEMPTS
    p._hole_tries = (p.episode, max(0, skill_hole.MAX_TRIES - n))
    st = skill_pocket._state(p); st.attempts, st.knocks = max(0, skill_pocket.MAX_ATTEMPTS - n), 0
    p.attempts = max(0, MAX_ATTEMPTS - n)


def goal_seats(p) -> list[str]:
    """Seats that change between the step-0 and the goal images (planner.GoalEvidence)."""
    ev = getattr(p, "evidence", None)
    return ev.filled(list(ev.seat_change)) if ev is not None else []


def seated(p, obs, joints, seats, dets) -> set[str]:
    """Seats where something arrived since the first survey view (same wrist pose: an exact pixel comparison) and,
    for a hole / pocket, a part sits on its centre (a bolt dropped beside the bore changes its pixels too)."""
    from .planner import GoalEvidence, seat_world
    from .policy import _rgb
    ev = GoalEvidence.from_images({"wrist": p.fb["ref"]}, {"wrist": _rgb(obs["images"]["wrist"])}, joints)
    out = set()
    for s in seats:
        x, y, z = seat_world(p.fixture, s)
        ch = ev.change_at((x, y, z), SEAT_R.get(s, 0.018))
        on = s == "tray" or any(math.dist(d["xy"], seen_xy(joints, (x, y, z))) < SEAT_DET for d in dets)
        if ch > SEATED and on:                       # nan (no view of it) is not counted
            out.add(s)
    return out


def on_done(p, obs, joints) -> None:
    """The policy reached "done" (finished, or a skill / grasp gave up): go to the survey pose and review."""
    fb = _fb(p, obs)
    if fb.get("final"):
        return
    p._push(motion.joint_path(p._last_q(), perception.SURVEY_Q), 1.0); p._hold(4, 1.0)
    p.phase = "fb_review"


def _review(p, obs, joints) -> None:
    fb, step = p.fb, int(obs.get("step") or 0)
    from .planner import plan_goals, seat_world
    from .policy import _rgb
    dets = perception.detect_parts(_rgb(obs["images"]["wrist"]), joints)
    seats = goal_seats(p) if fb.get("ref") is not None and p.fixture is not None else []
    ok = seated(p, obs, joints, seats, dets) if seats else set()
    fb["seated"] = ok
    if seats:
        for s in seats:
            sx, sy = seen_xy(joints, seat_world(p.fixture, s))
            near = [(round(math.dist(d["xy"], (sx, sy)), 3), round(d["length"], 3), round(d["width"], 3),
                     round(d.get("hole", 0), 2)) for d in dets if math.dist(d["xy"], (sx, sy)) < 0.08]
            p._say(f"check {s}: dets near (dist, len, width, hole) {near}")
    n, placed = p.n_goals or 0, p.placed
    if seats:
        missing = [s for s in seats if s not in ok]
        complete = not missing and placed >= n
    else:
        missing = []
        complete = not (p.todo or placed < n)
    p._say(f"check: goal seats {seats} filled {sorted(ok)}; placed {placed}/{n}; round {fb['rounds']}")
    if n and placed >= n and not fb.get("partial"):
        try:
            if not p._wants_left((obs.get("instruction") or "").lower()) and p._nudge_tray(step):
                return
        except Exception as exc:  # never break the episode
            p._say(f"tray nudge error {exc!r}")
    if complete and not fb.get("partial") and step <= RETRY_UNTIL and placed:
        try:      # a finished task ends the episode: still running with a named part unplaced means it was not seen
            if p._look_for_missing((obs.get("instruction") or "").lower(), dets, joints):
                p.todo = None
                _cap_tries(p, 3)
                return
        except Exception as exc:  # never break the episode
            p._say(f"missing-part look error {exc!r}")
    if complete or fb.get("partial"):
        fb["final"] = True; p.phase = "done"; return
    text = (obs.get("instruction") or "").lower()
    left = plan_goals(text, dets, p.fixture, evidence=p.evidence)
    left = [g for g in left if g["seat"] not in ok]
    if n and not left:
        p._say("check: the planner sees no part left to place; not retrying")   # never fall to word matching
    elif step <= RETRY_UNTIL and fb["rounds"] < MAX_ROUNDS:
        fb["rounds"] += 1
        p.placed = max(0, min(placed, n - len(missing))) if seats else placed
        # a goal whose seat the check found empty must be planned again: drop it from the planner's done list
        if missing and getattr(p, "done_goals", None):
            p.done_goals = [g for g in p.done_goals if g.get("seat") not in missing]
            p.goal = None
        if n and p.todo is not None:                 # the tray path pops one entry per placement
            p.todo = ["planned"] * max(1, n - p.placed)
        _cap_tries(p, 3)
        p.blocked, p.skill, p.measured = False, None, None
        if not n:                                    # the first plan found nothing: let the re-plan set the goal count
            p.n_goals = None
        fb.update(abandoned=set(), goal_tries={}, goal=None, tries=0, jobs=parse(obs.get("instruction") or ""))
        p._say(f"retry round {fb['rounds']}: re-survey and re-plan")
        p.phase = "survey"; return
    fb["partial"] = True                             # out of time: carry what is left for partial credit
    goal = getattr(p, "fb_goal", None)
    engage(p, obs, joints, goal if goal is not None and goal["seat"] not in ok else None)


def next_goal(p, goal, goals=()):
    """The planner's first goal the fallback has not given up on (the planner keeps listing a part left where it was)."""
    gave_up = (p.fb or {}).get("abandoned", set()) | (p.fb or {}).get("seated", set())
    nxt = next((g for g in (goal, *goals) if g["seat"] not in gave_up), None)
    if nxt is None:
        p.phase = "done"
        return None
    if p.fb is not None:                         # the skill varies its approach by attempt (0 = its first approach)
        tries = p.fb.setdefault("attempts", {})
        nxt["attempt"] = tries.get(nxt["seat"], 0)
        tries[nxt["seat"]] = nxt["attempt"] + 1
    return nxt


def _engage_goal(p, obs, joints, goal) -> None:
    from .policy import _rgb
    fb, seat, det = p.fb, goal["seat"], goal["part"]
    if seat is None or goal.get("reacquire"):  # no fixed seat or partial silhouette: skip fallback carry
        p.phase = "done"; return
    tries = fb.setdefault("goal_tries", {}).get(seat, 0)
    from .planner import _kind_of           # a missed grasp or a skill may have moved it: re-find it near where it was
    dets = perception.detect_parts(_rgb(obs["images"]["wrist"]), joints)
    same = [d for d in dets if _kind_of(d) == goal["kind"] and not _stays(p, d)]
    near = min(same, key=lambda d: math.dist(d["xy"], det["xy"]), default=None)
    if near is not None and math.dist(near["xy"], det["xy"]) < REFIND:
        det = goal["part"] = near
    elif seat != "tray" and any(g["seat"] == seat for g in p.done_goals):
        p._say(f"fallback: no live detection for previously placed {goal['kind']} -> {seat}; skipping")
        p.phase = "done"; return
    if not _may_carry(p, det, seat):
        p.phase = "done"; return
    fb["goal"], p.target, fb["seat"] = goal, det, seat
    near = p.fixture is not None and seat != "tray" and math.dist(det["xy"], seat_xy(p.fixture, seat)) < LEAVE_NEAR
    if p.fixture is not None and tries < MAX_TRIES and not near and p._plan_pick(joints):   # a tray goal is never in the tray
        fb["goal_tries"][seat] = tries + 1
        p._say(f"fallback: planner goal {goal['kind']} at {np.round(det['xy'], 3).tolist()} -> {seat} (try {tries + 1})")
        p.phase = "fb_check"; return
    p._say(f"fallback: planner goal -> {seat}: no more tries / no plan; on to the next goal")
    p.placed += 1; fb["goal"] = None          # give this goal up; the planner moves on (stops once all are counted)
    fb.setdefault("abandoned", set()).add(seat)
    p.phase = "survey"


def _may_carry(p, det, seat) -> bool:
    """Protect placements already made from an unconfirmed generic fixture carry."""
    from .planner import MOVED

    if seat == "tray" or not (p.placed > 0 or p.done_goals or p.fb.get("released")):
        return True
    ev = p.evidence
    if ev is not None and ev.part_change(det) >= MOVED and ev.filled([seat]):
        return True
    p._say(f"fallback: skipping unconfirmed carry to {seat} after a release")
    return False


def _stays(p, det) -> bool:
    """The goal images show this part where it is now (planner.GoalEvidence): it is not one to move."""
    from .planner import STAYS
    ev = getattr(p, "evidence", None)
    change = ev.part_change(det) if ev is not None else float("nan")
    return change == change and change < STAYS


def _place(p) -> bool:
    from .policy import CARRY_Z, RELEASE_Z, OPEN_STEPS, _near, _tool_yaw
    seat = p.fb["seat"]
    x, y = seat_xy(p.fixture, seat)
    yaw = _near(p.fixture[2], _tool_yaw(p._last_q())) if seat == "tray" else _tool_yaw(p._last_q())
    R = ik.rot_topdown(yaw)
    up = motion.cart_path(p._last_q(), list(geom.gripperframe(p._last_q())[:2, 3]) + [CARRY_Z], p.grasp_R)
    over = up and motion.move_to(up[-1], [x, y, CARRY_Z], R)
    down = over and motion.cart_path(over[-1], [x, y, RELEASE_Z if seat == "tray" else FIXTURE_RELEASE_Z], R)
    if not down:
        return False
    p._push(up, 0.0); p._push(over, 0.0); p._push(down, 0.0); p._hold(OPEN_STEPS, 1.0)
    back = motion.cart_path(p._last_q(), [x, y, CARRY_Z], R)
    if back:
        p._push(back, 1.0)
    p._push(motion.joint_path(p._last_q(), perception.SURVEY_Q), 1.0); p._hold(6, 1.0)
    return True


def step(p, obs, joints) -> None:
    """The fallback's own phases: fb_check (did the grasp hold?) and fb_survey (back at the survey pose: next part)."""
    from .policy import HELD
    grip = float(obs["proprio"]["gripper"])
    if p.phase == "fb_check":
        if HELD[0] < grip < HELD[1] and _place(p):
            p._say(f"fallback: holding (gripper {grip:.2f}); releasing over {p.fb['seat']}")
            if p.fb.get("goal") is not None:          # a planner goal: count it and hand back to the planner
                p.placed += 1; p.fb["goal"] = None; p.fb["to_planner"] = True
            else:
                p.fb["released"] = True            # a text-only release does not increment placed
                p.fb["jobs"].pop(0); p.fb["tries"] = 0
        else:
            p._say(f"fallback: grasp missed (gripper {grip:.2f})")
            p.blocked = grip >= HELD[1]
            p._push(motion.joint_path(p._last_q(), perception.SURVEY_Q), 1.0); p._hold(6, 1.0)
        p.phase = "fb_survey"
    elif p.phase == "fb_review":
        if np.abs(joints - np.asarray(perception.SURVEY_Q)).max() > 0.01:
            p._hold(4); return
        _review(p, obs, joints)
    elif p.phase == "fb_survey":
        if np.abs(joints - np.asarray(perception.SURVEY_Q)).max() > 0.01:
            p._hold(4); return
        fb = p.fb or {}                      # None when a skill gave up before the fallback ever ran
        if fb.pop("to_planner", False):
            p.phase = "survey"; return
        engage(p, obs, joints, fb.get("goal") or getattr(p, "fb_goal", None))
