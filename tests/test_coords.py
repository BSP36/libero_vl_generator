import numpy as np
import pytest

from libero_vl_generator.common.coords import to1000, box_to_1000, fmt_box, fmt_point, parse_boxes, iou, project_upright


def test_norm1000_rounding_and_clamp():
    assert to1000(0, 256) == 0 and to1000(256, 256) == 1000 and to1000(128, 256) == 500
    assert to1000(300, 256) == 1000 and to1000(-3, 256) == 0
    assert box_to_1000([107, 131, 141, 159], 256, 256) == [418, 512, 551, 621]


def test_format_is_plain_int_tuple():
    assert fmt_box([1, 2, 3, 4]) == "(1, 2, 3, 4)"
    assert fmt_point([10, 999]) == "(10, 999)"
    with pytest.raises(AssertionError):
        fmt_box([1.5, 2, 3, 4])
    with pytest.raises(AssertionError):
        fmt_box([1, 2, 3, 1001])


def test_parse_roundtrip_and_iou():
    b = [418, 512, 551, 621]
    assert parse_boxes(f"The black bowl is the object in {fmt_box(b)}.") == [[float(v) for v in b]]
    assert iou(b, b) == 1.0 and iou([0, 0, 10, 10], [10, 10, 20, 20]) == 0.0


def test_project_upright_flips_x_only():
    # identity-like camera: K with f=1, c=(128,128), point on the optical axis lands at the centre; +x in the
    # OpenCV image (raw[::-1]) becomes -x in the upright image (raw[::-1, ::-1]); y is unchanged
    M = np.array([[100.0, 0, 128, 0], [0, 100.0, 128, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    p = project_upright(M, np.array([[0, 0, 1.0], [0.5, 0.25, 1.0]]), 256, 256)
    assert np.allclose(p[0], [128, 128]) and np.allclose(p[1], [256 - 178, 153])
