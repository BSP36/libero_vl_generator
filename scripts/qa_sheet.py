#!/usr/bin/env python
"""QA of a built sample dir (no simulator): contact sheets per type, examples for a human review, box statistics.

  python scripts/qa_sheet.py --dir out/my_set [--set samples.jsonl] [--per-type 12] [--examples 8]
-> qa/sheet_<qtype>.png (selected samples, boxes drawn: base-view boxes on the base image, ground1_ego boxes on the wrist
   image, the gripper box, both_views as a base | wrist panel), qa/sheet_third_frame.png (place / terminal frames),
   qa/sheet_interior.png (random interior frames), qa/sheet_view_pairs.png (ground1 + ground1_ego on the same frame),
   qa/sheet_relation_support.png (relation answers with a real support), qa/random_<N>.{png,md} (--random N),
   qa/pool_<qtype>.png (random pool candidates), qa/examples.md (N per type: format, prompt_id, prompt, answer, image paths),
   qa/formats.md (one full user turn per prompt format), qa/box_stats.md (base and wrist grounding targets)."""
import argparse, json, random, sys, statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from libero_vl_generator.qa.sheets import sheet  # noqa: E402
from libero_vl_generator.common import profile  # noqa: E402


def load(p):
    return [json.loads(l) for l in open(p)] if p.exists() else []


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--set", default="samples.jsonl")
    ap.add_argument("--per-type", type=int, default=12); ap.add_argument("--examples", type=int, default=8)
    ap.add_argument("--random", type=int, default=0, help="also render N uniformly drawn samples for human review (qa/random_<N>.png + .md)")
    ap.add_argument("--frac", type=float, default=1.0, help="QA on a random fraction of the set (large sets: 0.01; written to qa/subset.jsonl)")
    a = ap.parse_args()
    for pf in (Path(a.dir) / f"{Path(a.set).stem}_profile.json", Path(a.dir) / "profile.json"):      # the profile the set was written with
        if pf.exists():
            profile.use(pf); break
    d = Path(a.dir).resolve(); qa = d / "qa"; qa.mkdir(exist_ok=True); rng = random.Random(0)
    sample, pool = load(d / a.set), load(d / "pool.jsonl")
    if a.frac < 1:
        sample = sorted(rng.sample(sample, max(1, round(a.frac * len(sample)))), key=lambda r: r["id"])
        with open(qa / "subset.jsonl", "w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in sample)
        pool = rng.sample(pool, min(len(pool), 20000)) if pool else pool
    for name, recs in (("sheet", sample), ("pool", pool)):
        by = defaultdict(list)
        for r in recs:
            by[r["qtype"]].append(r)
        for t, rs in by.items():
            pick = rs if name == "sheet" and len(rs) <= a.per_type else rng.sample(rs, min(a.per_type, len(rs)))
            sheet(d, sorted(pick, key=lambda r: r["id"]), qa / f"{name}_{t}.png")
    third = [r for r in sample if r["meta"]["frame_kind"] in ("place", "final")]
    sheet(d, sorted(third, key=lambda r: (r["meta"]["frame_kind"] != "place", r["id"]))[:24], qa / "sheet_third_frame.png")
    inter = [r for r in sample if r["meta"]["frame_kind"] == "interior"]
    sheet(d, sorted(rng.sample(inter, min(24, len(inter))), key=lambda r: r["id"]), qa / "sheet_interior.png")
    sup = [r for r in sample if r["qtype"] == "relation" and r["meta"].get("subtype") == "support"]       # real supports (drawers, containers, furniture)
    sheet(d, sorted(rng.sample(sup, min(24, len(sup))), key=lambda r: r["id"]), qa / "sheet_relation_support.png")
    if a.random:
        rr = sorted(random.Random(1).sample(sample, min(a.random, len(sample))), key=lambda r: r["id"])
        sheet(d, rr, qa / f"random_{a.random}.png")
        md = [f"# {len(rr)} random samples of {a.set} (seed 1; tiles in random_{a.random}.png, same order)", "",
              "| # | id | source | qtype | fmt | prompt_id | user turn (after the images) | answer | ok? |", "|---|---|---|---|---|---|---|---|---|"]
        for i, r in enumerate(rr):
            q = profile.question_of(r).replace("\n", " ").replace("|", "/")
            ans = profile.turns(r)[1].replace("\n", " ").replace("|", "/")
            md.append(f"| {i + 1} | `{r['id']}` | {r['source']} | {r['qtype']} | {r['format']} | {r['meta'].get('prompt_id', '')} | {q} | {ans} | |")
        (qa / f"random_{a.random}.md").write_text("\n".join(md) + "\n")
    g = defaultdict(dict)
    for r in sample:
        if r["qtype"] in ("ground1", "ground1_ego"):
            g[(r["meta"]["episode_id"], r["meta"]["frame"], r["meta"]["targets"][0]["entity"])][r["qtype"]] = r
    pairs = [x for v in sorted(g.items()) if len(v[1]) == 2 for x in (v[1]["ground1"], v[1]["ground1_ego"])]
    sheet(d, pairs[:24], qa / "sheet_view_pairs.png")
    # examples: selected samples, spread over episodes
    by = defaultdict(list)
    for r in rng.sample(sample, len(sample)):
        if len(by[r["qtype"]]) < a.examples and all(x["meta"]["episode_id"] != r["meta"]["episode_id"] for x in by[r["qtype"]]):
            by[r["qtype"]].append(r)
    for r in rng.sample(sample, len(sample)):
        if len(by[r["qtype"]]) < a.examples and r not in by[r["qtype"]]:
            by[r["qtype"]].append(r)
    lines = [f"# Examples ({a.examples} per type from {a.set}; question shown after the format's image prefix)", ""]
    for t, rs in by.items():
        lines += [f"## {t}", "", "| # | frame | fmt | prompt_id | question | answer | image(s) |", "|---|---|---|---|---|---|---|"]
        for i, r in enumerate(sorted(rs, key=lambda r: r["id"])):
            q = profile.question_of(r).replace("\n", " ").replace("|", "/")
            ans = profile.turns(r)[1].replace("\n", " ").replace("|", "/")
            im = " ".join(f"`{x}`" for x in (r["images"] if r["meta"].get("coords_view") in ("wrist", "both") else r["images"][:1]))
            lines.append(f"| {i + 1} | {r['meta']['episode_id']} f{r['meta']['frame']} ({r['meta']['frame_kind']}) | {r['format']} | {r['meta'].get('prompt_id', '')} | {q} | {ans} | {im} |")
        lines.append("")
    (qa / "examples.md").write_text("\n".join(lines))
    fm = ["# One full user turn per prompt format", ""]
    for f in profile.PREFIX:
        r = next((r for r in sample if r["format"] == f and r["qtype"] == "ground1"), None) or next((r for r in sample if r["format"] == f), None)
        if r:
            fm += [f"## {f} ({sum(x['format'] == f for x in sample)} samples) — images {r['images']}", "", "```", profile.turns(r)[0], "```",
                   "", "answer: `" + profile.turns(r)[1].replace("\n", "\\n") + "`", ""]
    (qa / "formats.md").write_text("\n".join(fm))
    # box statistics of the grounding targets (selected samples): size, occlusion by the arm
    st = []
    for r in sample:
        if r["qtype"] in ("ground1", "groundN", "relation", "ground_gripper", "ground1_ego"):
            for t in r["meta"]["targets"]:
                x1, y1, x2, y2 = t["bbox_px"]; area = (x2 - x1) * (y2 - y1)
                st.append((t["noun"], area / 65536, t["visible_px"] / max(1, area), t.get("robot_px_in_box", 0) / max(1, area), r["meta"]["frame_kind"], r["qtype"]))
    md = [f"# box stats ({a.set}: targets of ground1 + groundN + relation + ground_gripper + ground1_ego)", ""]
    for name, part in (("base-view targets (ground1, groundN, relation)", [s for s in st if s[5] in ("ground1", "groundN", "relation")]),
                       ("gripper (ground_gripper)", [s for s in st if s[5] == "ground_gripper"]),
                       ("Left-Wrist View targets (ground1_ego; robot px = gripper in the wrist image)", [s for s in st if s[5] == "ground1_ego"])):
        md += box_md(name, part)
    (qa / "box_stats.md").write_text("\n".join(md) + "\n"); print("\n".join(md))
    print("sheets:", sorted(p.name for p in qa.glob("*.png")))


def box_md(name, st):
    md = [f"## {name}", "", f"n = {len(st)}"]
    if st:
        md += [f"- box area / image: median {statistics.median(s[1] for s in st):.3f}, < 2 %: {sum(s[1] < .02 for s in st)}",
               f"- fill (visible px / box area): median {statistics.median(s[2] for s in st):.2f}",
               f"- arm/gripper px inside the box > 10 % of the box: {sum(s[3] > .1 for s in st)} (by frame kind: " +
               ", ".join(f"{k} {sum(1 for s in st if s[3] > .1 and s[4] == k)}" for k in ("t0", "grasp", "mid", "place", "final", "interior")) + ")"]
    return md + [""]


if __name__ == "__main__":
    main()
