#!/usr/bin/env python
"""Figures of README.md from a built sample dir (no simulator; needs matplotlib).

  python scripts/build_vl.py --out out/readme --episodes episodes.jsonl --image-pipeline native
  python scripts/make_readme_figures.py --dir out/readme --out docs/assets [--ids <sample id> ...] [--episode <episode id>]

samples.png      : one generated sample per question type (image with the answer's boxes, question, answer)
architecture.svg : the pipeline in one row, with small thumbnails of one episode (captured frames, segmentation, boxes)"""
import argparse, json, textwrap
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, FancyBboxPatch
from PIL import Image

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from libero_vl_generator.common import profile  # noqa: E402

INK, MUTED, RULE, CARD = "#e6edf3", "#9198a1", "#30363d", "#161b22"      # dark theme: light ink on dark cards
PAGE, PANEL = "#0d1117", "#0d1117"                                       # page behind the cards; panels inside a card
BOX = ["#e5484d", "#0090ff", "#30a46c", "#f5a524", "#8e4ec6", "#12a594"]
TYPES = ["ground1", "relation", "yn_pred", "task_progress", "groundN", "ground1_ego", "caption", "both_views"]
TITLE = {"ground1": "Grounding", "relation": "Spatial relation", "yn_pred": "Yes / no on a predicate", "task_progress": "Task progress",
         "groundN": "Multi-object grounding", "ground1_ego": "Grounding in the wrist view", "caption": "Caption",
         "both_views": "Cross-view visibility", "ground_gripper": "Gripper grounding", "yn_exist": "Existence",
         "yn_exist_ego": "Existence in the wrist view", "yn_left": "Left / right"}
KIND = {"t0": "start", "grasp": "first grasp", "place": "first place", "mid": "midpoint", "interior": "random interior", "final": "end"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK})


def img(d: Path, rel: str) -> np.ndarray:
    return np.asarray(Image.open(d / rel).convert("RGB"))


def draw_boxes(ax, boxes, labels=True, lw=2.0):
    placed = []
    for i, (b, name) in enumerate(boxes):
        x1, y1, x2, y2 = b; c = BOX[i % len(BOX)]
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec="white", lw=lw + 1.6))
        ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, ec=c, lw=lw))
        if labels:
            right = x1 > 0.6 * max(ax.get_xlim())          # near the right edge: let the label grow to the left
            below = any(abs(y1 - py) < 30 and abs(x1 - px) < 90 for px, py in placed)      # would cover an earlier label: go below the box
            placed.append((x1, y1))
            ax.text(x2 if right else x1, y2 + 3 if below else max(y1 - 3, 9), name, color="white", fontsize=7.5, va="top" if below else "bottom",
                    ha="right" if right else "left", bbox=dict(fc=c, ec="none", pad=1.2))


def show(ax, im):
    ax.imshow(im, interpolation="lanczos"); ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor(RULE)


def question(rec) -> str:
    return profile.question_of(rec).strip()


def pick(recs, ids):
    if ids:
        by = {r["id"]: r for r in recs}
        return [by[i] for i in ids]
    out, used = [], set()
    for t in TYPES:                      # one per type: an explained answer, a new episode each time, a late frame if possible
        cs = [r for r in recs if r["qtype"] == t and profile.two_view(r["format"]) and len(question(r)) < 120 and len(profile.turns(r)[1]) < 170]
        cs.sort(key=lambda r: (t == "relation" and r["meta"].get("subtype") != "support", r["meta"]["episode_id"] in used, r["meta"]["suite"] in {x["meta"]["suite"] for x in out[-2:]}, r["meta"]["answer_style"] != "explain", r["meta"]["frame_kind"] == "t0", r["id"]))
        if cs:
            out.append(cs[0]); used.add(cs[0]["meta"]["episode_id"])
    return out


def samples(d: Path, recs, out: Path, ids):
    sel = pick(recs, ids); n = len(sel); cols = 4; rows = (n + cols - 1) // cols
    fig = plt.figure(figsize=(cols * 3.5, rows * 5.0), dpi=160)
    for k, r in enumerate(sel):
        m = r["meta"]; cv = m.get("coords_view", "agentview"); tg = [t for t in (m["targets"] or []) if t.get("bbox_px")]
        x0, y0 = (k % cols) / cols, 1 - (k // cols + 1) / rows; w, h = 1 / cols, 1 / rows
        fig.add_artist(FancyBboxPatch((x0 + 0.012 * w * 4 / cols, y0 + 0.02 * h), w * 0.955, h * 0.955, boxstyle="round,pad=0,rounding_size=0.006",
                                      fc=CARD, ec=RULE, lw=0.8, transform=fig.transFigure, zorder=-10))
        fig.text(x0 + 0.05 * w, y0 + 0.93 * h, TITLE.get(r["qtype"], r["qtype"]), fontsize=10.5, weight="bold", va="center")
        fig.text(x0 + 0.95 * w, y0 + 0.93 * h, r["qtype"], fontsize=7.5, color=MUTED, va="center", ha="right", family="DejaVu Sans Mono")
        two = len(r["images"]) > 1 and cv in ("wrist", "both")
        if two:                          # base and wrist side by side
            a1 = fig.add_axes([x0 + 0.05 * w, y0 + 0.545 * h, 0.44 * w, 0.308 * h]); a2 = fig.add_axes([x0 + 0.51 * w, y0 + 0.545 * h, 0.44 * w, 0.308 * h])
            show(a1, img(d, r["images"][0])); show(a2, img(d, r["images"][1]))
            a1.set_title("Base View", fontsize=7.5, color=MUTED, pad=2); a2.set_title("Left-Wrist View", fontsize=7.5, color=MUTED, pad=2)
            if cv == "wrist":
                draw_boxes(a2, [(t["bbox_px"], t["noun"]) for t in tg])
            else:
                draw_boxes(a1, [(t["bbox_px"], t["noun"]) for t in tg], lw=1.4); draw_boxes(a2, [(t["wrist"]["bbox_px"], t["noun"]) for t in tg if t.get("wrist")], False, 1.4)
        else:
            a1 = fig.add_axes([x0 + 0.14 * w, y0 + 0.385 * h, 0.72 * w, 0.504 * h])
            show(a1, img(d, r["images"][0])); draw_boxes(a1, [(t["bbox_px"], t["noun"]) for t in tg])
        yq = 0.49 if two else 0.345
        q = textwrap.fill(question(r), 47); a = textwrap.fill(profile.turns(r)[1].replace("\n", " "), 47)
        fig.text(x0 + 0.05 * w, y0 + yq * h, "Q", fontsize=9, weight="bold", color=BOX[1], va="top")
        fig.text(x0 + 0.115 * w, y0 + yq * h, q, fontsize=8.3, va="top", linespacing=1.35)
        ya = y0 + yq * h - (q.count("\n") + 1) * 0.036 * h - 0.02 * h
        fig.text(x0 + 0.05 * w, ya, "A", fontsize=9, weight="bold", color=BOX[0], va="top")
        fig.text(x0 + 0.115 * w, ya, a, fontsize=8.3, va="top", linespacing=1.35)
        fig.text(x0 + 0.05 * w, y0 + 0.045 * h, textwrap.shorten(f"{KIND.get(m['frame_kind'], m['frame_kind'])} frame · {m['instruction']}", 64, placeholder=" …"), fontsize=6.6, color=MUTED, va="bottom")
    fig.savefig(out / "samples.png", facecolor=PAGE); plt.close(fig)
    return [r["id"] for r in sel]


def _seg(lab, names, ents):
    pal = np.array([[int(c[i:i + 2], 16) for i in (1, 3, 5)] for c in BOX], np.uint8)
    seg = np.full(lab.shape + (3,), 34, np.uint8); order = {names.index(e["name"]): k for k, e in enumerate(ents)}
    for idx, nm in enumerate(names):
        if idx in order:
            seg[lab == idx] = pal[order[idx] % len(pal)]
        elif nm in ("__robot__", "__gripper__"):
            seg[lab == idx] = (110, 118, 129)
    return seg


def architecture(d: Path, eid: str, recs, out: Path):
    """One row: input -> replay -> ground truth -> questions -> samples.jsonl, with small real thumbnails."""
    ep = json.load(open(d / "frames" / eid / "episode.json")); fr = ep["frames"]
    t = (ep.get("place") or {}).get("frame") or fr[-1]
    f = json.load(open(d / "frames" / eid / f"f{t:04d}.json")); cam = f["cams"]["agentview"]
    rgb = img(d, f"frames/{eid}/{cam['image']}"); lab = np.load(d / "frames" / eid / cam["label"])
    ents = [e for e in cam["entities"] if e.get("kind") and e.get("bbox_px")]
    W, H = 13.0, 3.5
    fig = plt.figure(figsize=(W, H), dpi=100)
    bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(0, H); bg.axis("off")
    cards = [(0.15, 2.25, "Input", "one episode"), (2.85, 3.3, "1  Replay", "in a fresh LIBERO environment"),
             (6.6, 2.75, "2  Ground truth", "read from the simulator"), (9.8, 3.05, "3  Questions", "12 types, about 20 per episode")]
    y0, ch = 0.2, 3.1
    for x, w, title, sub in cards:
        bg.add_patch(FancyBboxPatch((x, y0), w, ch, boxstyle="round,pad=0,rounding_size=0.08", fc=CARD, ec=RULE, lw=1))
        bg.text(x + 0.16, y0 + ch - 0.27, title, fontsize=11, weight="bold", va="center")
        bg.text(x + 0.16, y0 + ch - 0.56, sub, fontsize=8, color=MUTED, va="center")
    for x in (2.4, 6.15, 9.35):
        bg.annotate("", xy=(x + 0.45, y0 + ch / 2), xytext=(x, y0 + ch / 2), arrowprops=dict(arrowstyle="-|>", color="#8b949e", lw=1.6, mutation_scale=14))

    def pill(x, y, w, txt, sub=None, fc=PANEL):
        bg.add_patch(FancyBboxPatch((x, y), w, 0.5, boxstyle="round,pad=0,rounding_size=0.06", fc=fc, ec=RULE, lw=1))
        bg.text(x + 0.12, y + (0.32 if sub else 0.25), txt, fontsize=8.6, va="center", weight="bold" if sub else "normal")
        if sub:
            bg.text(x + 0.12, y + 0.13, sub, fontsize=6.8, color=MUTED, va="center")

    def thumb(x, y, size, im, title=None, interp="lanczos"):
        ax = fig.add_axes([x / W, y / H, size / W, size / H]); ax.imshow(im, interpolation=interp); ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_edgecolor(RULE)
        if title:
            bg.text(x + size / 2, y - 0.13, title, fontsize=7, color=MUTED, ha="center", va="center")
        return ax

    # input
    pill(0.33, 1.88, 1.9, "BDDL file", "scene, goal, instruction"); pill(0.33, 1.2, 1.9, "Initial state", "simulator state")
    pill(0.33, 0.52, 1.9, "Actions", "optional")
    # replay: three captured frames
    kinds = ep["frame_kinds"]; pick3 = [fr[0], (ep.get("grasp") or {}).get("frame") or fr[len(fr) // 2], fr[-1]]
    for k, tt in enumerate(pick3):
        thumb(3.02 + k * 1.0, 1.2, 0.94, img(d, f"frames/{eid}/f{tt:04d}_agentview.png"), KIND.get(kinds[str(tt)], kinds[str(tt)]))
    bg.text(3.02, 0.72, "open-loop, frames captured read-only", fontsize=7.6, va="center")
    bg.text(3.02, 0.47, "kept only if the goal is reached", fontsize=7.6, va="center")
    # ground truth: segmentation and boxes
    thumb(6.77, 1.2, 1.15, _seg(lab, f["label_names"], ents), "segmentation", "nearest")
    ax = thumb(8.03, 1.2, 1.15, rgb, "visible boxes")
    draw_boxes(ax, [(e["bbox_px"], "") for e in ents], labels=False, lw=1.2)
    bg.text(6.77, 0.72, "boxes from the segmentation render", fontsize=7.6, va="center")
    bg.text(6.77, 0.47, "relations, progress from BDDL predicates", fontsize=7.6, va="center")
    # questions: one real sample
    r = next((x for x in recs if x["meta"]["episode_id"] == eid and x["qtype"] == "ground1" and x["meta"]["answer_style"] == "sentence"), recs[0])
    bg.add_patch(FancyBboxPatch((9.97, 1.02), 2.71, 1.42, boxstyle="round,pad=0,rounding_size=0.06", fc=PANEL, ec=RULE, lw=1))
    q = textwrap.fill(textwrap.shorten(question(r), 100, placeholder=" ..."), 40); a = textwrap.fill(textwrap.shorten(profile.turns(r)[1], 80, placeholder=" ..."), 40)
    bg.text(10.07, 2.33, "Q", fontsize=8, weight="bold", color=BOX[1], va="top"); bg.text(10.27, 2.33, q, fontsize=7.2, va="top", linespacing=1.3)
    ya = 2.33 - (q.count("\n") + 1) * 0.17 - 0.1
    bg.text(10.07, ya, "A", fontsize=8, weight="bold", color=BOX[0], va="top"); bg.text(10.27, ya, a, fontsize=7.2, va="top", linespacing=1.3)
    bg.text(9.97, 0.72, "wording pools x answer styles x prompt formats", fontsize=7.4, va="center")
    bg.text(9.97, 0.47, "output:", fontsize=7.6, va="center"); bg.text(10.42, 0.47, "samples.jsonl + frames/*.png", fontsize=7.4, va="center", family="DejaVu Sans Mono")
    fig.savefig(out / "architecture.svg", transparent=True, metadata={"Date": None})      # dark cards on a transparent page; plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True); ap.add_argument("--out", default="docs/assets"); ap.add_argument("--ids", nargs="*")
    ap.add_argument("--episode", help="episode shown in architecture.svg (default: the first one with a grasp and a place frame)")
    a = ap.parse_args(); d = Path(a.dir); out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if (d / "profile.json").exists():
        profile.use(d / "profile.json")
    recs = [json.loads(l) for l in open(d / "samples.jsonl")]
    print("samples.png:", " ".join(samples(d, recs, out, a.ids)))
    eid = a.episode
    if not eid:
        for p in sorted((d / "frames").glob("*/episode.json")):
            e = json.load(open(p))
            if e["replay_check"]["PASS"] and e.get("grasp") and e.get("place") and len(e["frames"]) >= 6:
                eid = e["episode_id"]; break
    architecture(d, eid, recs, out); print("architecture.svg:", eid)


if __name__ == "__main__":
    main()
