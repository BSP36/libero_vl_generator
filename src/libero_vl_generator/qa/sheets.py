"""Contact sheets: one tile per sample = the view the answer refers to (2x, nearest) with every target box drawn (label =
noun) and the other view small in the corner, plus the question / answer text below. Base-view types draw on the base
view (the gripper box included); ground1_ego / yn_exist_ego draw on the wrist image with the base inset;
both_views shows a two-panel tile (base left, wrist right, each with its boxes of the listed objects). Used to verify
boxes by eye (MSAA edge ids, occlusion by the arm, boxes of large fixtures, view mix-ups)."""
from __future__ import annotations

import textwrap
from pathlib import Path

from PIL import Image, ImageDraw

COLORS = [(255, 40, 40), (40, 220, 40), (60, 140, 255), (255, 200, 0), (255, 0, 255), (0, 230, 230)]
TILE = 512; TEXT_H = 150


def _boxes(img: Image.Image, boxes: list[tuple[list[int], str]], scale: float) -> None:
    d = ImageDraw.Draw(img)
    for i, (b, label) in enumerate(boxes):
        x1, y1, x2, y2 = [v * scale for v in b]; c = COLORS[i % len(COLORS)]
        d.rectangle([x1, y1, x2 - 1, y2 - 1], outline=c, width=2); d.text((x1 + 3, y1 + 2), label, fill=c)


def _img(sample_dir: Path, rel: str, size: int) -> Image.Image:
    return Image.open(sample_dir / rel).convert("RGB").resize((size, size), Image.NEAREST)


def tile(sample_dir: Path, rec: dict) -> Image.Image:
    tg = [t for t in (rec["meta"]["targets"] or []) if t.get("bbox_px")]
    cv = rec["meta"].get("coords_view", "agentview")
    if cv == "both":
        half = TILE // 2; main = Image.new("RGB", (TILE, TILE), (255, 255, 255))
        b = _img(sample_dir, rec["images"][0], half); w = _img(sample_dir, rec["images"][1], half)
        _boxes(b, [(t["bbox_px"], t["noun"]) for t in tg], half / 256)
        _boxes(w, [(t["wrist"]["bbox_px"], t["noun"]) for t in tg if t.get("wrist")], half / 256)
        main.paste(b, (0, half // 2)); main.paste(w, (half, half // 2))
        ImageDraw.Draw(main).text((4, half // 2 - 14), "base (agentview)", fill=(0, 0, 0))
        ImageDraw.Draw(main).text((half + 4, half // 2 - 14), "wrist view", fill=(0, 0, 0))
    else:
        mi, inset = (1, 0) if cv == "wrist" else (0, 1)
        main = _img(sample_dir, rec["images"][mi], TILE)
        _boxes(main, [(t["bbox_px"], t["noun"]) for t in tg], TILE / 256)
        if len(rec["images"]) > 1:
            main.paste(_img(sample_dir, rec["images"][inset], 128), (TILE - 130, TILE - 130))
        ImageDraw.Draw(main).text((4, 4), "wrist view" if cv == "wrist" else "base view", fill=(255, 255, 0))
    out = Image.new("RGB", (TILE, TILE + TEXT_H), (255, 255, 255)); out.paste(main, (0, 0)); d = ImageDraw.Draw(out)
    from ..common import profile
    q = profile.question_of(rec); a = profile.turns(rec)[1]
    txt = f"{rec['id'].split('_', 1)[1]} [{rec['format']} {rec['meta'].get('prompt_id', '')}]\nQ: {q}\nA: {a}"
    y = TILE + 3
    for line in sum((textwrap.wrap(l, 92) or [""] for l in txt.split("\n")), [])[:10]:
        d.text((4, y), line, fill=(0, 0, 0)); y += 14
    return out


def sheet(sample_dir: Path, recs: list[dict], out: Path, cols: int = 4) -> None:
    if not recs:
        return
    tiles = [tile(sample_dir, r) for r in recs]; rows = (len(tiles) + cols - 1) // cols
    W, H = tiles[0].size; img = Image.new("RGB", (cols * W, rows * H), (200, 200, 200))
    for i, t in enumerate(tiles):
        img.paste(t, ((i % cols) * W, (i // cols) * H))
    img.save(out)
