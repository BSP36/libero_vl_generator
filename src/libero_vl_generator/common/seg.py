"""Segmentation -> per-entity visible boxes (docs/data_format.md).

Input is the UPRIGHT (180 deg turned) MuJoCo segmentation render (H, W, 2) = (objtype, objid) and a lookup
geom id -> entity index (-1 = not an entity). The render is multisampled, so edge pixels decode to spurious
geom ids scattered over the image: connected components smaller than MIN_CC px are dropped (otherwise a box
stretches to the image border). A box is the bounding rectangle of the VISIBLE pixels (occluded parts are not
included); it is used for questions only when the entity has >= MIN_VISIBLE px."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

MJOBJ_GEOM = 5
MIN_CC = 8          # px at 256 (scaled by (size / 256) ** 2)
MIN_VISIBLE = 100   # px at 256


def label_map(seg_upright: np.ndarray, geom2ent: np.ndarray) -> np.ndarray:
    """(H, W) int16 entity index per pixel, -1 where no entity (before the component filter)."""
    objtype, objid = seg_upright[..., 0], seg_upright[..., 1]
    lab = np.full(objtype.shape, -1, np.int16)
    isg = (objtype == MJOBJ_GEOM) & (objid >= 0) & (objid < len(geom2ent))
    lab[isg] = geom2ent[objid[isg]]
    return lab


def filter_components(lab: np.ndarray, n_ent: int, min_cc: int) -> np.ndarray:
    out = lab.copy()
    for i in range(n_ent):
        mk = lab == i
        if not mk.any():
            continue
        cc, ncc = ndimage.label(mk)
        sz = ndimage.sum(mk, cc, range(1, ncc + 1))
        keep = [j + 1 for j, v in enumerate(np.atleast_1d(sz)) if v >= min_cc]
        out[mk & ~np.isin(cc, keep)] = -1
    return out


def boxes(lab: np.ndarray, n_ent: int) -> list[tuple[int, list[int] | None]]:
    """[(visible_px, [x1, y1, x2, y2] exclusive) or (0, None)] per entity index."""
    res = []
    for i in range(n_ent):
        ys, xs = np.nonzero(lab == i)
        res.append((int(len(xs)), [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1] if len(xs) else None))
    return res


def entity_boxes(seg_upright: np.ndarray, geom2ent: np.ndarray, n_ent: int, size_ref: int = 256) -> tuple[np.ndarray, list]:
    """Full pipeline: label map, component filter (MIN_CC scaled to the resolution), boxes."""
    h = seg_upright.shape[0]
    mc = max(1, int(round(MIN_CC * (h / size_ref) ** 2)))
    lab = filter_components(label_map(seg_upright, geom2ent), n_ent, mc)
    return lab, boxes(lab, n_ent)
