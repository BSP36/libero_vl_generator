"""Coordinate conventions.

Boxes are kept as integers, 0-1000 normalised, origin top-left of the UPRIGHT image (the simulator render turned by 180 deg,
im[::-1, ::-1], as LIBERO policies see it), x right, y down, order (x1, y1, x2, y2); x2 / y2 are exclusive
pixel edges (xs.max() + 1). How a box is written in an answer is set by the output profile (common/profile.py); the
default is a plain parenthesised tuple with ', ' separators."""
from __future__ import annotations

import re

import numpy as np


def to1000(v: float, size: int) -> int:
    return int(min(1000, max(0, round(1000.0 * float(v) / size))))


def box_to_1000(box_px, w: int, h: int) -> list[int]:
    x1, y1, x2, y2 = box_px
    return [to1000(x1, w), to1000(y1, h), to1000(x2, w), to1000(y2, h)]


def point_to_1000(pt_px, w: int, h: int) -> list[int]:
    return [to1000(pt_px[0], w), to1000(pt_px[1], h)]


def fmt_box(b) -> str:
    """Box text of an answer: the active profile's template (default '(x1, y1, x2, y2)', integers 0-1000)."""
    assert len(b) == 4 and all(isinstance(v, (int, np.integer)) and 0 <= v <= 1000 for v in b), b
    from . import profile
    return profile.box_text([int(v) for v in b])


def fmt_point(p) -> str:
    assert len(p) == 2 and all(isinstance(v, (int, np.integer)) and 0 <= v <= 1000 for v in p), p
    return f"({int(p[0])}, {int(p[1])})"


NUM = r"(-?\d+(?:\.\d+)?)"
BOX_RE = re.compile(r"\(\s*" + r",\s*".join([NUM] * 4) + r"\s*\)")
POINT_RE = re.compile(r"\(\s*" + NUM + r",\s*" + NUM + r"\s*\)")


def parse_boxes(text: str) -> list[list[float]]:
    return [[float(x) for x in m.groups()] for m in BOX_RE.finditer(text)]


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1]) + max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def project_upright(M: np.ndarray, pts_world: np.ndarray, w: int, h: int) -> np.ndarray:
    """World points (N, 3) -> continuous pixel coordinates (N, 2) in the UPRIGHT image.

    M is robosuite's get_camera_transform_matrix(sim, cam, h, w) (K @ inv(extrinsic), OpenCV convention), whose
    (u, v) index the vertically flipped raw render (raw[::-1]); the upright image is raw[::-1, ::-1] =
    (raw[::-1])[:, ::-1], hence x_up = w - u, y_up = v. Checked against the gripper segmentation on every frame
    (`eef_in_gripper_box` of the frame record)."""
    p = np.asarray(pts_world, float).reshape(-1, 3)
    hom = np.concatenate([p, np.ones((len(p), 1))], 1) @ np.asarray(M, float).T
    u, v = hom[:, 0] / hom[:, 2], hom[:, 1] / hom[:, 2]
    return np.stack([w - u, v], 1)
