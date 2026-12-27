"""Image pipeline of the stored PNGs (docs/data_format.md). A LIBERO policy usually sees frames rendered at 128 px and upscaled to
256 (bilinear); 'r128_bilinear' (default) stores every agentview / wrist PNG after a
256 -> 128 -> 256 PIL BILINEAR round-trip so the VL images have the policy's input sharpness. Geometry is identical: label
maps, boxes and camera matrices are those of the 256 px render. 'native' keeps the 256 px render."""
from __future__ import annotations

import numpy as np
from PIL import Image

PIPELINES = ("r128_bilinear", "native")
DEFAULT = "r128_bilinear"


def apply(rgb: np.ndarray, pipeline: str = DEFAULT) -> np.ndarray:
    if pipeline == "native":
        return rgb
    if pipeline != "r128_bilinear":
        raise ValueError(pipeline)
    im = Image.fromarray(np.ascontiguousarray(rgb))
    W, H = im.size
    return np.asarray(im.resize((W // 2, H // 2), Image.BILINEAR).resize((W, H), Image.BILINEAR))
