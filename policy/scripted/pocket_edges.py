"""Fit the visible mouth, throat and floor edges of M24, M30 and M36 pockets."""
from __future__ import annotations

import math
import cv2
import numpy as np
from scipy.optimize import minimize

from . import geom

SUPPORTED_POCKETS = frozenset(("hex_m24", "hex_m30", "hex_m36"))


def measure(rgb, joints, xy_guess, flat_yaw, seat_name):
    from .skill_pocket import _pocket_model

    seat = geom.G()["seats_in_fixture_frame"][seat_name]
    T, f = geom.wrist_camera(joints), geom.focal("wrist")
    grey = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (3, 3), 0)
    edges = cv2.Canny(grey, 30, 90)
    distance = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 5)
    model = _pocket_model(seat_name)
    model += [(model[1][0], seat["floor_z"])]
    angles = np.arange(6) * math.pi / 3
    normals = np.column_stack((np.cos(angles), np.sin(angles)))
    c, s = math.cos(flat_yaw), math.sin(flat_yaw)
    rotation = np.array([[c, -s], [s, c]])
    guess = np.asarray(xy_guess)

    def costs(offsets):
        centres = guess + np.atleast_2d(offsets) * .001
        values = []
        for points, z in model:
            world = np.empty((len(centres), len(points), 3))
            world[:, :, :2] = points @ rotation.T + centres[:, None, :]
            world[:, :, 2] = z
            uv, depth = geom.project(T, f, world.reshape(-1, 3))
            uv = uv.reshape(len(centres), len(points), 2).astype(np.float32) - .5
            valid = (depth.reshape(len(centres), -1) > 0)
            valid &= ((uv >= [1, 1]) & (uv <= [638, 358])).all(axis=2)
            # A ray to a lower edge is visible only if it passes through both upper openings.
            for level, apothem in ((seat["top_z"], seat["across_flats"] / 2 + seat["chamfer"]),
                                   (seat["top_z"] - seat["chamfer"], seat["across_flats"] / 2)):
                if level <= z:
                    continue
                hit = world + (T[:3, 3] - world) * ((level - z) / (T[2, 3] - z))
                local = (hit[:, :, :2] - centres[:, None, :]) @ rotation
                valid &= (local @ normals.T).max(axis=2) <= apothem + 1e-6
            d = cv2.remap(distance, uv[:, :, 0], uv[:, :, 1], cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=8)
            count = valid.sum(axis=1)
            score = (np.minimum(d, 8) * valid).sum(axis=1) / np.maximum(count, 1)
            values.append(np.where(count >= 24, score, 1e3))
        return np.mean(values, axis=0)

    grid = np.arange(-8, 8.01, 1.)
    x, y = np.meshgrid(grid, grid)
    candidates = np.column_stack((x.ravel(), y.ravel()))
    scores = costs(candidates)
    initial = candidates[int(scores.argmin())]
    result = minimize(lambda p: float(costs(p)[0]), initial, method="Powell", bounds=((-10, 10), (-10, 10)),
                      options={"xtol": .02, "ftol": 1e-4, "maxiter": 30})
    if not np.isfinite(result.fun) or result.fun >= 2.5 or np.linalg.norm(result.x) >= 8:
        return None
    xy = guess + result.x * .001
    model_name = "visible mouth/throat/floor"
    # Independently registered neighbouring openings can disambiguate a shadow on this pocket.
    # Keep their correction only when it agrees with the local fit; both fits require visible recesses.
    from .seat_refine import _from_neighbours
    fixture_yaw = flat_yaw - seat["flat_normal_yaw_rel"]
    fc, fs = math.cos(fixture_yaw), math.sin(fixture_yaw)
    origin = guess - np.array([[fc, -fs], [fs, fc]]) @ seat["local_xy"]
    registered = _from_neighbours(rgb, joints, seat_name, [*origin, fixture_yaw])
    if registered is not None and np.linalg.norm(np.asarray(registered[:2]) - xy) < .0015:
        offset = (np.asarray(registered[:2]) - guess) * 1000
        score = float(costs(offset)[0])
        if np.linalg.norm(offset) < 8 and score < 2.5:
            xy, result.fun = np.asarray(registered[:2]), score
            model_name = "visible edges + neighbouring openings"
    return dict(xy=xy.tolist(), flat_yaw=flat_yaw, score=float(result.fun),
                shift=float(np.linalg.norm(xy - guess)), model=model_name)
