from pathlib import Path

import numpy as np

from libero_vl_generator.common import seg

DATA = Path(__file__).parent / "data"


def test_component_filter_drops_msaa_specks():
    s = np.zeros((32, 32, 2), np.int32); s[..., 1] = -1
    s[4:14, 4:14] = (5, 0)            # a 10x10 object (geom 0 -> entity 0)
    s[30, 30] = (5, 0)                # an isolated MSAA edge pixel decoding to geom 0
    s[20:22, 20:22] = (5, 1)          # 4 px of entity 1 (< MIN_CC): dropped entirely
    lab, bx = seg.entity_boxes(s, np.array([0, 1], np.int16), 2, size_ref=32)
    assert bx[0] == (100, [4, 4, 14, 14])          # exclusive x2 / y2, the speck does not stretch the box
    assert bx[1] == (0, None)


def test_non_geom_pixels_ignored():
    s = np.zeros((16, 16, 2), np.int32); s[..., 0] = 6; s[..., 1] = 0     # objtype 6 (not a geom)
    lab, bx = seg.entity_boxes(s, np.array([0], np.int16), 1, size_ref=16)
    assert bx[0] == (0, None) and (lab == -1).all()


def test_boxes_reproduce_saved_frame():
    """A real label map (frame 0 of a LIBERO demonstration, agentview, upright 256 px) and the boxes the render stage wrote for it."""
    z = np.load(DATA / "f0000_agentview_label.npz")
    got = seg.boxes(z["label"], len(z["names"]))
    for i, (npx, box) in enumerate(got):
        assert npx == int(z["visible"][i])
        assert (box or [-1] * 4) == [int(v) for v in z["bbox"][i]]
    names = list(z["names"]); bowl = names.index("akita_black_bowl_1")
    assert got[bowl][0] >= seg.MIN_VISIBLE
