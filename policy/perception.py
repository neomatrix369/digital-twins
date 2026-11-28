"""Classical part detection for the Reality Check cell.

Runtime code: numpy + opencv only. Finds the grey PLA fasteners on the table in the
left/right (and optionally wrist) views, back-projects blob centroids to 3D in the
UR base_link frame and fuses the two side views by proximity. The table plane is
z = TABLE_Z; side cameras are treated at their NOMINAL cell.json poses (judging jitters
them ~1.5 cm/1.5 deg, so single-view XY has a systematic cm-scale bias that stereo
fusion mostly removes).

Numbers below are copied from engine/rc_engine/assets/cell/cell.json (the judged
configuration); the policy cannot read the bundle.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import cv2
import numpy as np

from .kinematics import HOME_Q, WRIST_FOVY, wrist_camera_pose

TABLE_Z = -0.187  # tabletop height in base_link (cell.json table_z_in_base)

# Nominal side cameras: base-frame position and xyaxes (columns of the rotation are the
# camera x/y axes in base frame; z = x cross y; the view direction is -z). fovy degrees.
_SIDE_CAMS = {
    "left": {"pos": [1.0258, 0.3027, 0.0043],
             "x": [-0.57209, 0.82018, -0.00376], "y": [-0.09034, -0.05846, 0.99419],
             "fovy": 54.9},
    "right": {"pos": [1.1212, -0.1976, 0.3731],
             "x": [0.43279, 0.90074, -0.03695], "y": [-0.59615, 0.3167, 0.73777],
             "fovy": 54.9},
}
# The wrist camera rides on the tool: its base-frame pose is FK of the current joints
# (policy/kinematics.py, validated against MjData in sim_tools/check_fk.py).

# Tabletop spawn region in base xy (parts live off the fixture's -y side, plus margin).
ROI_X = (0.35, 1.05)
ROI_Y = (-0.65, 0.32)
# Nominal fixture footprint centre/half-extents (base xy): blobs whose projected centre
# lands well inside it are the fixture body, not a part (leaning parts sit on its rim).
FIXTURE_XY = (0.594, 0.009)
FIXTURE_HALF = (0.125, 0.115)
FIXTURE_YAW = -math.pi / 2

SAT_MAX = 80      # grey PLA vs wood/fixture/robot
VAL_MIN = 105
BRIGHT_VAL_MIN = 155
AREA_MIN = 25     # px^2, a far M16 bolt is ~200
AREA_MAX = 25000
STEREO_GATE = 0.04   # m between two views' plane-projected centres
RAY_MISS_MAX = 0.05  # m, closest approach of two centroid rays


@dataclass
class CameraModel:
    K: np.ndarray          # 3x3 intrinsics
    T_base_cam: np.ndarray  # 4x4, columns of R are the camera axes in base frame

    @property
    def pos(self) -> np.ndarray:
        return self.T_base_cam[:3, 3]

    def ray(self, u: float, v: float) -> np.ndarray:
        """Unit ray in base frame through pixel (u, v)."""
        fx, fy = self.K[0, 0], self.K[1, 1]
        d = self.T_base_cam[:3, :3] @ np.array([(u - self.K[0, 2]) / fx,
                                                -(v - self.K[1, 2]) / fy, -1.0])
        return d / np.linalg.norm(d)

    def project(self, p: np.ndarray) -> np.ndarray | None:
        """Base-frame point -> pixel, or None behind the camera."""
        c = self.T_base_cam[:3, :3].T @ (np.asarray(p, float) - self.pos)
        depth = -c[2]
        if depth <= 1e-6:
            return None
        return np.array([self.K[0, 2] + self.K[0, 0] * c[0] / depth,
                         self.K[1, 2] - self.K[1, 1] * c[1] / depth])


def _T(pos, x, y) -> np.ndarray:
    x = np.asarray(x, float)
    x /= np.linalg.norm(x)
    z = np.cross(x, np.asarray(y, float))
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, y / np.linalg.norm(y), z])
    T[:3, 3] = pos
    return T


def _K(fovy: float, w: int = 640, h: int = 360) -> np.ndarray:
    f = 0.5 * h / math.tan(math.radians(0.5 * fovy))
    return np.array([[f, 0.0, 0.5 * w], [0.0, f, 0.5 * h], [0.0, 0.0, 1.0]])


def nominal_cameras(wrist: bool = True, joint_pos: np.ndarray = HOME_Q
                    ) -> dict[str, "CameraModel"]:
    cams = {name: CameraModel(_K(d["fovy"]), _T(d["pos"], d["x"], d["y"]))
            for name, d in _SIDE_CAMS.items()}
    if wrist:
        cams["wrist"] = CameraModel(_K(WRIST_FOVY), wrist_camera_pose(joint_pos))
    return cams


@dataclass
class Detection:
    xyz_base: np.ndarray
    size_px: float
    size_m: float
    elongation: float
    yaw: float = 0.0          # major-axis direction in base XY (atan2), best view
    views: list[str] = field(default_factory=list)
    score: float = 0.0


def _plane_xy(cam: CameraModel, u: float, v: float, z: float) -> np.ndarray:
    """Where the pixel's ray meets the horizontal plane z, base frame. None if parallel."""
    o, d = cam.pos, cam.ray(u, v)
    if abs(d[2]) < 1e-9:
        return o[:2]
    t = (z - o[2]) / d[2]
    return o[:2] + t * d[:2] if t > 0 else o[:2]


def _roi_mask(cam: CameraModel, w: int, h: int, z: float) -> np.ndarray:
    """Pixels whose ray hits the plane z inside the tabletop spawn region."""
    uu, vv = np.meshgrid(np.arange(w), np.arange(h))
    fx, fy = cam.K[0, 0], cam.K[1, 1]
    dirs = np.stack([(uu - cam.K[0, 2]) / fx, -(vv - cam.K[1, 2]) / fy,
                     -np.ones_like(uu)], axis=-1)
    dirs = dirs @ cam.T_base_cam[:3, :3].T
    o = cam.pos
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(np.abs(dirs[..., 2]) > 1e-9, (z - o[2]) / dirs[..., 2], -1.0)
    xy = o[:2] + t[..., None] * dirs[..., :2]
    return ((t > 0) & (xy[..., 0] > ROI_X[0]) & (xy[..., 0] < ROI_X[1])
            & (xy[..., 1] > ROI_Y[0]) & (xy[..., 1] < ROI_Y[1])).astype(np.uint8)


def _in_fixture(xy: np.ndarray, fixture_xy: np.ndarray, fixture_yaw: float) -> bool:
    c, s = math.cos(fixture_yaw), math.sin(fixture_yaw)
    dx, dy = xy[0] - fixture_xy[0], xy[1] - fixture_xy[1]
    u, v = c * dx + s * dy, -s * dx + c * dy
    m = 0.012  # only the fixture core; leaning parts rest on its rim
    return abs(u) < FIXTURE_HALF[0] - m and abs(v) < FIXTURE_HALF[1] - m


def _blobs(img: np.ndarray, cam: CameraModel, name: str,
           fixture_xy: np.ndarray, fixture_yaw: float,
           val_min: int = VAL_MIN) -> list[dict]:
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    grey = ((hsv[..., 1] < SAT_MAX) & (hsv[..., 2] > val_min)).astype(np.uint8)
    mask = cv2.morphologyEx(grey & _roi_mask(cam, img.shape[1], img.shape[0], TABLE_Z + 0.01),
                            cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab, stats, cents = cv2.connectedComponentsWithStats(mask)
    out = []
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if not AREA_MIN <= area <= AREA_MAX:
            continue
        pts = np.column_stack(np.where(lab == i))[:, ::-1].astype(np.float32)  # (x, y)
        cx, cy = cents[i]
        axes = cv2.fitEllipse(pts)[1] if len(pts) >= 5 else (1.0, 1.0)
        major_px, minor_px = float(max(axes)), float(max(min(axes), 1.0))
        elong = major_px / minor_px
        mean_v = float(hsv[..., 2][lab == i].mean())
        xy_far = _plane_xy(cam, cx, cy, TABLE_Z + 0.008)   # nut/washer top
        # A part lying on the table has its blob's lower edge at table height; an elevated
        # bright thing (fixture lettering, a lit wall patch) casts its lowest pixels'
        # ray-plane hit several cm away from the centre's. Reject those.
        bottom = pts[pts[:, 1] >= np.percentile(pts[:, 1], 95)]
        bx, by = bottom[:, 0].mean(), bottom[:, 1].mean()
        bxy = _plane_xy(cam, bx, by, TABLE_Z)
        if np.linalg.norm(bxy - xy_far) > 0.06:
            continue
        # Fixture lettering/rim glare sits ON the blue body: if much of the blob's outline
        # borders fixture-blue pixels it is print, not a part (a part leaning on the
        # fixture touches blue along a short arc only).
        ring = cv2.dilate((lab == i).astype(np.uint8), np.ones((9, 9), np.uint8)) & (lab != i)
        if ring.any():
            hs = hsv[..., 0][ring.astype(bool)]
            ss = hsv[..., 1][ring.astype(bool)]
            if float(((hs > 90) & (hs < 120) & (ss > 60)).mean()) > 0.25:
                continue
        # Clipped specular streaks on the wood are thin and blown-out; real PLA tops out ~230.
        if elong > 2.6 and mean_v > 228:
            continue
        # Estimate the part's table footprint centre from its silhouette. The blob's lower
        # edge is the table contact (a lying round part's underside sits right below its
        # axis; a flat part's lower edge is its near rim), so it anchors better than a
        # guessed part-top height. Round blobs (flat nut/washer) get pushed inland by
        # their ground radius; elongated ones take the contact line itself.
        depth0 = np.linalg.norm(np.append(xy_far - cam.pos[:2], TABLE_Z + 0.01 - cam.pos[2]))
        minor_m = minor_px * depth0 / cam.K[0, 0]
        major_m = major_px * depth0 / cam.K[0, 0]
        u = xy_far - bxy
        un = np.linalg.norm(u)
        u = u / un if un > 1e-6 else np.array([0.0, 0.0])
        if elong > 1.8:
            xy = bxy
            h_top = float(np.clip(0.5 * minor_m, 0.006, 0.05))
        else:
            xy = bxy + u * float(np.clip(0.5 * major_m, 0.006, 0.05))
            h_top = float(np.clip(0.3 * minor_m, 0.003, 0.03))
        # Near-grazing views (left camera sits ~6 deg over the tabletop): the contact-line
        # projection is the only stable single-view anchor; centroid-at-height amplifies
        # any top-height error ~4x.
        vd = -cam.T_base_cam[:3, 2]
        elev = math.degrees(math.asin(-float(vd[2])))
        if elev < 20:
            xy = bxy + u * float(np.clip(0.5 * minor_m, 0.0, 0.03))
        if _in_fixture(xy, fixture_xy, fixture_yaw):
            continue
        # Major-axis direction in base XY: PCA direction in the image, both ends
        # projected onto the table plane (for grasping a lying bolt across its shaft).
        _, evecs = np.linalg.eigh(np.cov(pts.T))
        duv = evecs[:, -1] * major_px / 4
        dxy = (_plane_xy(cam, cx + duv[0], cy + duv[1], TABLE_Z)
               - _plane_xy(cam, cx - duv[0], cy - duv[1], TABLE_Z))
        yaw = math.atan2(dxy[1], dxy[0])
        out.append({"view": name, "u": float(cx), "v": float(cy), "area": area,
                    "xy": xy, "ray": cam.ray(cx, cy), "h_top": h_top,
                    "major_px": float(major_px), "elong": float(elong), "minor_m": minor_m,
                    "yaw": yaw})
    return out


def _fuse(a: dict, b: dict, cams: dict[str, CameraModel]) -> tuple[np.ndarray, float]:
    """Closest point between two centroid rays -> fused xyz and the miss distance."""
    oa, da = cams[a["view"]].pos, a["ray"]
    ob, db = cams[b["view"]].pos, b["ray"]
    w0 = oa - ob
    aa, bb, cc = 1.0, float(da @ db), 1.0
    dd, ee = float(da @ w0), float(db @ w0)
    den = aa * cc - bb * bb
    if abs(den) < 1e-9:
        return 0.5 * (np.append(a["xy"], TABLE_Z + a["h_top"]) +
                      np.append(b["xy"], TABLE_Z + b["h_top"])), 1e9
    s, t = (bb * ee - cc * dd) / den, (aa * ee - bb * dd) / den
    pa, pb = oa + s * da, ob + t * db
    return 0.5 * (pa + pb), float(np.linalg.norm(pa - pb))


def _blue_mask(img: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    return ((hsv[..., 0] > 90) & (hsv[..., 0] < 120)
            & (hsv[..., 1] > 60) & (hsv[..., 2] > 60)).astype(np.uint8)


def _hull_outline(pts: np.ndarray, n: int = 24) -> np.ndarray:
    """Evenly sampled points on the convex hull of projected 2D points."""
    hull = cv2.convexHull(pts.astype(np.float32)).reshape(-1, 2)
    seg = np.linalg.norm(np.roll(hull, -1, 0) - hull, axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.linspace(0, s[-1], n, endpoint=False)
    out = np.empty((n, 2))
    for i in range(n):
        k = int(np.searchsorted(s, t[i], "right") - 1)
        k = min(k, len(hull) - 1)
        f = 0.0 if seg[k] < 1e-9 else (t[i] - s[k]) / seg[k]
        out[i] = hull[k] + f * (hull[(k + 1) % len(hull)] - hull[k])
    return out


def _fixture_box(pose: np.ndarray) -> np.ndarray:
    """8 box corners (base frame) for fixture pose offset (dx, dy, dyaw)."""
    dx, dy, dyaw = pose
    hx, hy = FIXTURE_HALF
    yaw = FIXTURE_YAW + dyaw
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[FIXTURE_XY[0] + dx + c * lx - s * ly,
                      FIXTURE_XY[1] + dy + s * lx + c * ly, z]
                     for lx in (-hx, hx) for ly in (-hy, hy)
                     for z in (TABLE_Z, TABLE_Z + 0.115)])


def calibrate_cameras(images: dict[str, np.ndarray],
                      cams: dict[str, CameraModel] | None = None
                      ) -> tuple[dict[str, CameraModel], np.ndarray]:
    """Register the side cameras and the fixture together: jointly fit the fixture's
    pose offset (dx, dy, dyaw) and a 2D image shift per side camera, minimising the
    Chamfer distance between each view's blue-fixture mask and the projected box
    silhouette (coarse-to-fine). Separates camera jitter (~1.5 cm/1.5 deg judged)
    from the fixture's own pose jitter. Returns (cams, fixture_pose_offset). The
    wrist camera is bolted on: unchanged. Falls back to nominal if a view's mask
    is unusable."""
    if cams is None:
        cams = nominal_cameras()
    views = [n for n in ("left", "right") if n in images and n in cams]
    dists = {}
    bounds = {}
    for name in views:
        m = _blue_mask(np.asarray(images[name]))
        if int(m.sum()) < 3000:
            continue
        dists[name] = cv2.distanceTransform((1 - m).astype(np.uint8), cv2.DIST_L2, 3)
        edge = (m - cv2.erode(m, np.ones((5, 5), np.uint8))).astype(np.uint8)
        bounds[name] = np.column_stack(np.where(edge > 0))[:, ::-1].astype(np.float32)
    if not dists:
        return cams, np.zeros(3)
    views = list(dists)

    def cost(p: np.ndarray) -> float:
        box = _fixture_box(p[:3])
        total = 0.0
        for k, name in enumerate(views):
            cam = cams[name]
            K = cam.K.copy()
            K[0, 2] += p[3 + 2 * k]
            K[1, 2] += p[4 + 2 * k]
            c2 = CameraModel(K, cam.T_base_cam)
            pts = np.array([c2.project(w) if c2.project(w) is not None else [np.nan] * 2
                            for w in box])
            if not np.isfinite(pts).all():
                return 1e9
            outline = _hull_outline(pts, 48)
            xi = np.clip(outline[:, 0].astype(int), 0, 639)
            yi = np.clip(outline[:, 1].astype(int), 0, 359)
            total += float(dists[name][yi, xi].mean())
            # symmetric: mask boundary pixels to the predicted outline
            canvas = np.zeros((360, 640), np.uint8)
            cv2.polylines(canvas, [np.round(outline).astype(np.int32)], True, 1, 1)
            d2 = cv2.distanceTransform(1 - canvas, cv2.DIST_L2, 3)
            bp = bounds[name]
            sel = np.random.default_rng(0).choice(len(bp), min(60, len(bp)), replace=False)
            xi2 = np.clip(bp[sel, 0].astype(int), 0, 639)
            yi2 = np.clip(bp[sel, 1].astype(int), 0, 359)
            total += float(d2[yi2, xi2].mean())
        return total

    p = np.zeros(3 + 2 * len(views))
    steps = (0.02, 0.01, 0.005, 0.002)               # metres/rad pose, x8 px for shifts
    for h in steps:
        for _ in range(8):
            improved = False
            for k in range(len(p)):
                d = h if k < 3 else h * 8.0
                for sgn in (1.0, -1.0):
                    q = p.copy()
                    q[k] += sgn * d
                    if cost(q) < cost(p):
                        p = q
                        improved = True
            if not improved:
                break
    out = dict(cams)
    for k, name in enumerate(views):
        cam = cams[name]
        K = cam.K.copy()
        K[0, 2] += p[3 + 2 * k]
        K[1, 2] += p[4 + 2 * k]
        out[name] = CameraModel(K, cam.T_base_cam)
    return out, p[:3]


@dataclass
class Scene:
    """Everything perception knows about the table: parts, the fitted fixture pose and
    the (possibly re-registered) camera models used."""
    parts: list[Detection]
    fixture_xy: np.ndarray   # base frame, metres
    fixture_yaw: float       # radians
    cams: dict[str, CameraModel]


# Seat centres in the fixture's local frame (metres), plus seat floor height above the
# table. Numbers copied from the engine's fixture spec
# (engine/rc_engine/assets/fixture/fixture_v3.json: tray inner_x/inner_y centre, bores[],
# hex_pockets[]; floor_z mm -> m) — same source as fixture.seats_for().
_SEATS = {  # seat_id: (local_x, local_y, floor_z)
    "tray": (-0.0735, 0.0, 0.004),
    "bore_m24": (0.0072, 0.086, 0.040),
    "bore_m16": (0.0072, 0.0035, 0.060),
    "bore_m30": (0.0072, -0.0825, 0.010),
    "hex_m30": (0.07735, 0.0775, 0.102),
    "hex_m36": (0.07735, -0.005, 0.100),
    "hex_m24": (0.07735, -0.0825, 0.105),
}


def seat_targets(scene: Scene) -> dict[str, np.ndarray]:
    """Placement targets in base frame: tray centre, each bore, each hex pocket,
    at the scene's fitted fixture pose. z is the seat floor (where a part rests)."""
    c, s = math.cos(scene.fixture_yaw), math.sin(scene.fixture_yaw)
    out = {}
    for seat_id, (lx, ly, fz) in _SEATS.items():
        out[seat_id] = np.array([scene.fixture_xy[0] + c * lx - s * ly,
                                 scene.fixture_xy[1] + s * lx + c * ly,
                                 TABLE_Z + fz])
    return out


def detect_scene(images: dict[str, np.ndarray],
                 cams: dict[str, CameraModel] | None = None,
                 calibrate: bool = False,
                 joint_pos: np.ndarray = HOME_Q) -> Scene:
    """Find every fastener on the table and fit the fixture pose. `images`: RGB arrays
    keyed 'wrist/left/right'; `cams`: nominal CameraModels (default: built-in cell.json
    values, wrist from FK at `joint_pos`). With calibrate, each side camera is first
    re-registered on the fixture and the fixture's own pose jitter is fitted too."""
    if cams is None:
        cams = nominal_cameras(wrist="wrist" in images, joint_pos=joint_pos)
    fixture_xy = np.array(FIXTURE_XY)
    fixture_yaw = FIXTURE_YAW
    if calibrate:
        cams, off = calibrate_cameras(images, cams)
        fixture_xy = fixture_xy + off[:2]
        fixture_yaw += float(off[2])
    blobs = []
    for name, cam in cams.items():
        if name in images:
            img = np.asarray(images[name])
            low = _blobs(img, cam, name, fixture_xy, fixture_yaw)
            bright = _blobs(img, cam, name, fixture_xy, fixture_yaw, BRIGHT_VAL_MIN)
            for b in low:
                b["brightness_score"] = 0.15
            for b in bright:
                b["brightness_score"] = 1.0
                if not any(np.linalg.norm(b["xy"] - a["xy"]) < 0.025 for a in low):
                    low.append(b)
                else:
                    nearest = min(low, key=lambda a: np.linalg.norm(b["xy"] - a["xy"]))
                    nearest["brightness_score"] = 1.0
            blobs += low

    # Greedy stereo association on the closest approach of the two blobs' centroid
    # rays (robust to per-camera jitter; plane-projected gates are not). Then let
    # a third view join if its ray passes near the fused point.
    order = {"left": 0, "right": 1, "wrist": 2}
    pairs = []
    for i in range(len(blobs)):
        for j in range(i + 1, len(blobs)):
            if blobs[i]["view"] == blobs[j]["view"]:
                continue
            a, b = blobs[i], blobs[j]
            plane_gap = float(np.linalg.norm(a["xy"] - b["xy"]))
            if plane_gap > STEREO_GATE:
                continue
            xyz, miss = _fuse(a, b, cams)
            if miss < RAY_MISS_MAX and ROI_X[0] - 0.05 < xyz[0] < ROI_X[1] + 0.05 \
                    and ROI_Y[0] - 0.05 < xyz[1] < ROI_Y[1] + 0.05 \
                    and TABLE_Z - 0.02 < xyz[2] < TABLE_Z + 0.09:
                # Ray midpoint when the rays nearly cross; otherwise the mean of the
                # two plane-projected centres (bounded, symmetric errors).
                if miss > 0.03 or plane_gap < 0.05:
                    xyz = np.append(0.5 * (a["xy"] + b["xy"]),
                                    TABLE_Z + 0.5 * (a["h_top"] + b["h_top"]))
                pairs.append((miss + 0.5 * plane_gap, i, j, xyz))
    pairs.sort()
    used: set[int] = set()
    dets: list[Detection] = []
    for miss, i, j, xyz in pairs:
        if i in used or j in used:
            continue
        a, b = blobs[i], blobs[j]
        views = sorted([a["view"], b["view"]], key=order.get)
        # Third view joins if its centroid ray passes near the fused point.
        for k, c in enumerate(blobs):
            if k in used or c["view"] in views:
                continue
            d = c["ray"] @ (xyz - cams[c["view"]].pos)
            if np.linalg.norm(cams[c["view"]].pos + d * c["ray"] - xyz) < RAY_MISS_MAX:
                views.append(c["view"])
                views.sort(key=order.get)
                used.add(k)
        cam = cams[a["view"]]
        depth = np.linalg.norm(xyz - cam.pos)
        size_m = a["major_px"] * depth / cam.K[0, 0]
        used |= {i, j}
        dets.append(Detection(xyz, a["major_px"], float(size_m), a["elong"], a["yaw"],
                              views,
                              score=float(a["area"] * a["brightness_score"] +
                                          b["area"] * b["brightness_score"] - miss * 1000.0)))
    for i, a in enumerate(blobs):
        if i in used:
            continue
        xyz = np.append(a["xy"], TABLE_Z + a["h_top"])
        cam = cams[a["view"]]
        depth = np.linalg.norm(xyz - cam.pos)
        size_m = float(a["major_px"] * depth / cam.K[0, 0])
        dets.append(Detection(xyz, a["major_px"], size_m,
                              a["elong"], a["yaw"], [a["view"]],
                              score=(0.25 if a["view"] == "wrist" else 0.5) *
                                    float(a["area"] * a["brightness_score"])))
    dets = [d for d in dets if d.score >= 10.0 and d.size_m <= 0.15]
    dets.sort(key=lambda d: -d.score)
    return Scene(dets, fixture_xy, fixture_yaw, cams)


def detect_parts(images: dict[str, np.ndarray],
                 cams: dict[str, CameraModel] | None = None,
                 calibrate: bool = False,
                 joint_pos: np.ndarray = HOME_Q) -> list[Detection]:
    """Thin wrapper over detect_scene for callers that only want the parts."""
    return detect_scene(images, cams, calibrate, joint_pos).parts
