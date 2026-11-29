"""Learned part labels (YOLO, trained in sim: training/detector/modal_detector.py) on top of the classic detector.

The classic detector (perception.detect_parts) finds parts and their geometry well, but its kind and size come from
survey footprints, which misread leaning / standing bolts (a leaning M24 reads as a nut 9 times in 10) and sizes.
`load()` wraps perception.detect_parts so every view the policy takes (survey, whole-table views, close-ups in the
skills) also runs the YOLO model and tags each classic detection whose pixel centre lies in a confident box:
d["yolo"] = class name, d["yolo_conf"]. planner.kind_scores / size_of use the tag when present.

Weights: $RC_WEIGHTS_DIR/detector/parts.pt (default /weights). No weights, no ultralytics or any error: nothing is
wrapped and the policy behaves exactly as without it. RC_DETECTOR=0 disables it.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

SUBDIR = "detector"
FILE = "parts.pt"
MIN_CONF = 0.6
_MODEL = None
_DEVICE = "cpu"


def _weights() -> Path | None:
    for root in dict.fromkeys((os.environ.get("RC_WEIGHTS_DIR") or "/weights", "/weights")):
        p = Path(root) / SUBDIR / FILE
        if p.is_file():
            return p
    return None


def load(log=print) -> bool:
    """Load the model and wrap perception.detect_parts. True when active."""
    global _MODEL, _DEVICE
    if os.environ.get("RC_DETECTOR", "1") == "0":
        log("detector off (RC_DETECTOR=0)"); return False
    path = _weights()
    if path is None:
        log("detector off (no weights)"); return False
    try:
        for d in ("/scratch/yolo", "/tmp/yolo"):        # ultralytics writes settings; only /scratch is writable judged
            try:
                Path(d).mkdir(parents=True, exist_ok=True)
                os.environ.setdefault("YOLO_CONFIG_DIR", d)
                break
            except OSError:
                continue
        os.environ.setdefault("YOLO_OFFLINE", "1")
        import torch
        from ultralytics import YOLO
        _DEVICE = 0 if torch.cuda.is_available() else "cpu"
        model = YOLO(str(path))
        model.predict(np.zeros((360, 640, 3), np.uint8), imgsz=640, device=_DEVICE, verbose=False)   # warm-up
        _MODEL = model
    except Exception as exc:  # noqa: BLE001 - the policy must run without it
        log(f"detector off ({exc!r})"); _MODEL = None; return False
    from . import perception
    if not getattr(perception.detect_parts, "_yolo_wrapped", False):
        perception.detect_parts = _wrap(perception.detect_parts)
    log(f"detector loaded from {path} on {_DEVICE}")
    return True


def boxes(rgb: np.ndarray) -> list[tuple[str, float, tuple[float, float, float, float]]]:
    """[(class name, confidence, (x0, y0, x1, y1))] for an RGB image."""
    if _MODEL is None:
        return []
    res = _MODEL.predict(np.ascontiguousarray(rgb[..., ::-1]), imgsz=640, conf=MIN_CONF, device=_DEVICE,
                         verbose=False)[0]
    names = res.names
    out = []
    for xyxy, c, k in zip(res.boxes.xyxy.tolist(), res.boxes.conf.tolist(), res.boxes.cls.tolist()):
        out.append((names[int(k)], float(c), tuple(float(v) for v in xyxy)))
    return out


def tag(dets: list[dict], found) -> list[dict]:
    """Attach the most confident box containing each detection's pixel centre."""
    for d in dets:
        uv = d.get("uv")
        if uv is None:
            continue
        best = None
        for name, conf, (x0, y0, x1, y1) in found:
            if x0 <= uv[0] <= x1 and y0 <= uv[1] <= y1 and (best is None or conf > best[1]):
                best = (name, conf)
        if best is not None:
            d["yolo"], d["yolo_conf"] = best
    return dets


def _wrap(fn):
    def detect_parts(rgb, *args, **kwargs):
        dets = fn(rgb, *args, **kwargs)
        try:
            tag(dets, boxes(np.asarray(rgb)))
        except Exception:  # noqa: BLE001 - labels are optional
            pass
        return dets
    detect_parts._yolo_wrapped = True
    detect_parts.__doc__ = fn.__doc__
    return detect_parts


def label(d: dict) -> tuple[str, int, bool] | None:
    """(kind, size, standing) from a detection's YOLO tag, or None."""
    name = d.get("yolo")
    if not name or d.get("yolo_conf", 0.0) < MIN_CONF:
        return None
    parts = name.split("_")
    return parts[0], int(parts[1][1:]), parts[-1] == "up"
