"""Camera perception for the scripted policy (base_link frame, metres).

Fixture: fit the fixture's 3D outline (its collision boxes, from the engine) to the cyan pixels of the WRIST camera,
whose pose is exact from the joint angles (the side cameras jitter +-1.5 cm / +-1.5 deg per episode).
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from . import geom

TABLE_Z = -0.187
SCALE = 0.25  # work at 160x90 for the outline search


def cyan_mask(rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return ((h >= 85) & (h <= 105) & (s >= 90) & (v >= 70)).astype(np.uint8)


def _fixture_corners() -> np.ndarray:
    pts = []
    for b in geom.G()["fixture_boxes_in_fixture_frame"]:
        R, p, hx = np.asarray(b["R"]), np.asarray(b["pos"]), np.asarray(b["half"])
        for sx in (-1, 1):
            for sy in (-1, 1):
                for sz in (-1, 1):
                    pts.append(p + R @ (hx * [sx, sy, sz]))
    return np.asarray(pts)


_CORNERS = None


def fixture_points(x: float, y: float, yaw: float) -> np.ndarray:
    global _CORNERS
    if _CORNERS is None:
        _CORNERS = _fixture_corners()
    c, s = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    return _CORNERS @ R.T + np.array([x, y, TABLE_Z])


def _outline_mask(T_cam, f, pose, shape) -> np.ndarray:
    uv, depth = geom.project(T_cam, f, fixture_points(*pose))
    uv = uv[depth > 0] * SCALE
    m = np.zeros(shape, np.uint8)
    if len(uv) >= 3:
        cv2.fillConvexPoly(m, cv2.convexHull(uv.astype(np.float32)).astype(np.int32), 1)
    return m


def _box_corners_local():
    out = []
    for b in geom.G()["fixture_boxes_in_fixture_frame"]:
        R, p, hx = np.asarray(b["R"]), np.asarray(b["pos"]), np.asarray(b["half"])
        out.append(np.array([p + R @ (hx * [sx, sy, sz]) for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]))
    return out


_BOXES = None


def _shape_mask(T_cam, f, pose, shape) -> np.ndarray:
    """The fixture's full silhouette: every collision box filled on its own (keeps the tray / block / plate shape)."""
    global _BOXES
    if _BOXES is None:
        _BOXES = _box_corners_local()
    x, y, yaw = pose
    c, s_ = math.cos(yaw), math.sin(yaw)
    R = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]]); t = np.array([x, y, TABLE_Z])
    allpts = np.concatenate(_BOXES) @ R.T + t
    uv, depth = geom.project(T_cam, f, allpts)
    uv = (uv * SCALE).astype(np.float32)
    m = np.zeros(shape, np.uint8)
    for k in range(len(_BOXES)):
        q = uv[8 * k: 8 * k + 8]
        if (depth[8 * k: 8 * k + 8] > 0).all():
            cv2.fillConvexPoly(m, cv2.convexHull(q).astype(np.int32), 1)
    return m


def fit_fixture(wrist_rgb: np.ndarray, joint_pos, guess=(0.594, 0.009, -math.pi / 2), keep: int = 6):
    """(x, y, yaw) of the fixture from the wrist image.
    1) coarse grid on the convex outline (fast) -> the best `keep` distinct candidates;
    2) refine each on the full box-by-box silhouette against the raw cyan mask; return the best."""
    T, f = geom.wrist_camera(joint_pos), geom.focal("wrist")
    obs = cv2.resize(cyan_mask(wrist_rgb), None, fx=SCALE, fy=SCALE, interpolation=cv2.INTER_NEAREST)
    obs = cv2.morphologyEx(obs, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    hull = np.zeros_like(obs)
    cnts, _ = cv2.findContours(obs, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if cnts:
        cv2.fillConvexPoly(hull, cv2.convexHull(np.vstack(cnts)), 1)
    def iou(a, b):
        u = float((a | b).sum()) or 1.0
        return float((a & b).sum()) / u
    cands = []
    gx, gy, gyaw = guess
    for x in np.arange(gx - 0.07, gx + 0.07 + 1e-9, 0.01):
        for y in np.arange(gy - 0.07, gy + 0.07 + 1e-9, 0.01):
            for yaw in np.arange(gyaw - math.radians(20), gyaw + math.radians(20) + 1e-9, math.radians(4)):
                cands.append((iou(_outline_mask(T, f, (x, y, yaw), hull.shape), hull), (float(x), float(y), float(yaw))))
    cands.sort(reverse=True)
    picked = []
    for sc, p in cands:
        if all(abs(p[0] - q[0]) > 0.015 or abs(p[1] - q[1]) > 0.015 or abs(p[2] - q[2]) > math.radians(6) for q in picked):
            picked.append(p)
        if len(picked) >= keep:
            break
    best, bs = picked[0], -1.0
    for start in picked:
        cur, cs = start, iou(_shape_mask(T, f, start, obs.shape), obs)
        for span, step, yspan, ystep in ((0.015, 0.005, math.radians(6), math.radians(2)),
                                         (0.005, 0.0015, math.radians(2), math.radians(0.5)),
                                         (0.0015, 0.0005, math.radians(0.5), math.radians(0.125))):
            cx, cy, cyaw = cur
            for x in np.arange(cx - span, cx + span + 1e-9, step):
                for y in np.arange(cy - span, cy + span + 1e-9, step):
                    for yaw in np.arange(cyaw - yspan, cyaw + yspan + 1e-9, ystep):
                        sc = iou(_shape_mask(T, f, (x, y, yaw), obs.shape), obs)
                        if sc > cs:
                            cs, cur = sc, (float(x), float(y), float(yaw))
        if cs > bs:
            bs, best = cs, cur
    return best, bs


# ------------------------------------------------------------------ parts (survey view, wrist camera)
TABLE_CENTRE, TABLE_HALF = (0.621, 0.0361), (0.5320, 1.2737)  # cell.json: 1.064 x 2.547 m, long side along base y


def table_mask(T_cam, f, margin: float = 0.01) -> np.ndarray:
    """Pixels whose ray hits the tabletop rectangle (everything else - floor, walls - is excluded)."""
    vs, us = np.mgrid[0:360:4, 0:640:4]
    P = geom.to_plane(T_cam, f, np.stack([us.ravel(), vs.ravel()], 1).astype(float), TABLE_Z)
    ok = (np.abs(P[:, 0] - TABLE_CENTRE[0]) < TABLE_HALF[0] - margin) & (np.abs(P[:, 1] - TABLE_CENTRE[1]) < TABLE_HALF[1] - margin)
    ok &= geom.ray(T_cam, f, np.stack([us.ravel(), vs.ravel()], 1).astype(float))[:, 2] < 0
    return cv2.resize(ok.reshape(vs.shape).astype(np.uint8), (640, 360), interpolation=cv2.INTER_NEAREST).astype(bool)


SURVEY_Q = (-2.907, -1.663, -1.732, -1.318, 1.571, 0.627)   # gripperframe (0.75, 0, 0.40) top-down: sees the whole spawn area


def view_settled(joints, target, after_release: bool = False) -> bool:
    """The unloaded wrist can settle with a small roll error after a fixture release.

    Projection uses measured joints for the resulting image.
    """
    error = np.abs(np.asarray(joints) - target)
    return error[:5].max() <= 0.01 and error[5] <= (0.035 if after_release else 0.01)
_ROBOT = None


def _robot_mask() -> np.ndarray:
    global _ROBOT
    if _ROBOT is None:
        from pathlib import Path
        _ROBOT = np.load(Path(__file__).with_name("survey_gripper_mask.npy"))
    return _ROBOT


def detect_parts(rgb: np.ndarray, joint_pos, fixture_pose=None, plane_dz: float = 0.01, local: bool = False,
                 near_fixture: bool = False, local_contrast: int = 35):
    """Grey parts on the table in a top-down wrist image. Returns a list of dicts in base frame:
    xy (centroid), axis_yaw (long axis), length, width, area (m^2), ring (has a hole), pixels."""
    T, f = geom.wrist_camera(joint_pos), geom.focal("wrist")
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    s, v = hsv[..., 1].astype(int), hsv[..., 2].astype(int)
    cyan = cyan_mask(rgb)
    if not near_fixture:
        cyan = cv2.dilate(cyan, np.ones((9, 9), np.uint8))
    excl = _robot_mask().copy() | cyan.astype(bool)
    excl |= ~table_mask(T, f)
    table_v = np.median(v[~excl])
    if local:   # close-up: brighter than the table around it (the arm's shadow can cover the part)
        vb = v.astype(np.uint8).copy(); vb[excl] = int(table_v)
        bg = cv2.medianBlur(vb, 61).astype(int)
        cand = ((v > bg + local_contrast) & (s < 75) & ~excl).astype(np.uint8)
    else:
        cand = ((v > table_v + 45) & (s < 75) & ~excl).astype(np.uint8)
    cand = cv2.morphologyEx(cand, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(cand, 8)
    border = cv2.dilate(excl.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    border[:3, :] = border[-3:, :] = True
    border[:, :3] = border[:, -3:] = True
    out = []
    for k in range(1, n):
        if stats[k, cv2.CC_STAT_AREA] < 25:
            continue
        ys, xs = np.where(lab == k)
        P = geom.to_plane(T, f, np.stack([xs, ys], 1).astype(float), TABLE_Z + plane_dz)[:, :2]
        c = P.mean(0); C = np.cov((P - c).T); w, V = np.linalg.eigh(C); ax = V[:, 1]
        proj = (P - c) @ ax; perp = (P - c) @ V[:, 0]
        blob = (lab == k).astype(np.uint8)
        filled = blob.copy(); cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(filled, cnts, -1, 1, -1)
        hole = float(filled.sum() - blob.sum()) / max(1.0, float(filled.sum()))
        px_area = (geom.to_plane(T, f, np.array([[320.0, 180.0], [321.0, 180.0], [320.0, 181.0]]), TABLE_Z + plane_dz))
        # signed bolt direction: the head end of the footprint is wider than the tip end
        lo, hi = proj.min(), proj.max(); band = 0.25 * (hi - lo)
        w_hi = np.ptp(perp[proj > hi - band]) if (proj > hi - band).sum() > 2 else 0.0
        w_lo = np.ptp(perp[proj < lo + band]) if (proj < lo + band).sum() > 2 else 0.0
        head_yaw = float(math.atan2(ax[1], ax[0])) if w_hi >= w_lo else float(math.atan2(-ax[1], -ax[0]))
        head_end, tail_end = (c + ax * hi, c + ax * lo) if w_hi >= w_lo else (c + ax * lo, c + ax * hi)  # footprint ends
        # hex flats: 6-fold mean direction of the outline's edge normals (in the table plane)
        flat_yaw = 0.0
        if cnts:
            cpts = cnts[0][:, 0, :].astype(float)
            if len(cpts) >= 6:
                Q = geom.to_plane(T, f, cpts, TABLE_Z + plane_dz)[:, :2]
                e = np.roll(Q, -1, 0) - Q; L = np.linalg.norm(e, axis=1)
                nrm = np.arctan2(-e[:, 0], e[:, 1])
                flat_yaw = float(math.atan2((L * np.sin(6 * nrm)).sum(), (L * np.cos(6 * nrm)).sum()) / 6)
        out.append({"xy": c.tolist(), "axis_yaw": float(math.atan2(ax[1], ax[0])), "head_yaw": head_yaw, "head_end": head_end.tolist(), "tail_end": tail_end.tolist(), "flat_yaw": flat_yaw,
                    "length": float(proj.max() - proj.min()),
                    "width": float(perp.max() - perp.min()), "hole": hole, "pixels": int(len(xs)),
                    "uv": [float(xs.mean()), float(ys.mean())],
                    "cut": bool(border[ys, xs].any())})   # touches the view edge / robot / fixture: may be partly hidden
    return out
