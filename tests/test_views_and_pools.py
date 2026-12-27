"""Prompt pools, wrist-view / gripper types, interior frames, formats (no simulator)."""
import json
import random
import warnings
from collections import Counter

import pytest

from libero_vl_generator.common import interior, prompts
from libero_vl_generator.common.coords import box_to_1000, fmt_box
from libero_vl_generator.tasks import REGISTRY, EGO_TYPES
from libero_vl_generator.tasks.select import select, assign_formats, select_gate, GATE_HELDOUT_QUOTA, TARGET_SHARE, MINOR_SHARE
from libero_vl_generator.writers.jsonl import record, wording

from test_templates import frame, EP, _e, two_atom_frame


def ego_frame(kind="t0", t=0, dup_in_both=False):
    f = frame(kind); f["frame"] = t
    f["cams"]["agentview"]["entities"].append({"name": "__gripper__", "visible_px": 900, "bbox_px": [90, 20, 140, 60], "bbox_1000": box_to_1000([90, 20, 140, 60], 256, 256)})
    f["cams"]["wrist"]["entities"] = [_e("plate_1", [0, 10, 120, 90]),            # visible in both views
                                      _e("cookies_1", [150, 140, 200, 200]),      # visible in both views
                                      _e("akita_black_bowl_2", [10, 150, 40, 170]),  # duplicated noun, 900 px in the base view
                                      dict(_e("wooden_cabinet_1", [0, 0, 1, 1], "fixture"), visible_px=0, bbox_px=None, bbox_1000=None),
                                      {"name": "__gripper__", "visible_px": 9000, "bbox_px": [0, 200, 256, 256], "bbox_1000": [0, 781, 1000, 1000]}]
    if not dup_in_both:
        f["cams"]["wrist"]["entities"] = [e for e in f["cams"]["wrist"]["entities"] if e["name"] != "akita_black_bowl_2"]
    return f


def test_ground1_ego_uses_the_wrist_label_map():
    f = ego_frame(dup_in_both=True); cs = REGISTRY["ground1_ego"].candidates(f, EP, random.Random(0))
    w = {e["name"]: e for e in f["cams"]["wrist"]["entities"]}
    assert {c.key for c in cs} == {"plate_1", "cookies_1"}                  # black bowl duplicated in the scene: not asked
    for c in cs:
        assert c.coords_view == "wrist" and c.targets[0]["view"] == "wrist"
        assert c.targets[0]["bbox_1000"] == w[c.key]["bbox_1000"] and fmt_box(w[c.key]["bbox_1000"]) in c.answer
        assert "{view2}" in c.question
    r = record(EP, f, cs[0], "two_view_plain", 0); assert r["meta"]["coords_view"] == "wrist" and "in the second image?" in r["conversations"][0]["value"]


def test_ego_types_never_in_format_a():
    f = ego_frame()
    for t in EGO_TYPES:
        for c in REGISTRY[t].candidates(f, EP, random.Random(0)):
            with pytest.raises(ValueError):
                record(EP, f, c, "one_view", 0)
    eps = []
    for i in range(20):
        fc = [(ego_frame(k, t), None) for k, t in (("t0", 0), ("grasp", 30), ("interior", 50), ("final", 100))]
        fc = [(fr, {q: m.candidates(fr, EP, random.Random(i)) for q, m in REGISTRY.items()}) for fr, _ in fc]
        eps.append((dict(EP, episode_id=f"E{i}"), fc))
    sel = select(eps, random.Random(0)); fm = assign_formats(sel, random.Random(0))
    assert {c.qtype for _, _, c in sel} >= EGO_TYPES | {"ground_gripper"}
    assert all(f != "one_view" for (_, _, c), f in zip(sel, fm) if c.qtype in EGO_TYPES)
    assert {c.qtype for _, _, c in sel} <= set(TARGET_SHARE) | set(MINOR_SHARE)


def test_both_views_order_and_skip_rules():
    assert REGISTRY["both_views"].candidates(ego_frame(dup_in_both=True), EP, random.Random(0)) == []   # a duplicated noun is in both views
    f = ego_frame()
    c, = REGISTRY["both_views"].candidates(f, EP, random.Random(0))
    assert c.answer == "The objects visible in both views are the plate and the cookie box."   # base x: plate 40, cookie box 100
    xs = [(t["bbox_1000"][0] + t["bbox_1000"][2]) for t in c.targets]; assert xs == sorted(xs) and all("wrist" in t for t in c.targets)
    f["cams"]["wrist"]["entities"][0]["visible_px"] = 50                       # plate: 1..99 px in the wrist view -> undecidable
    assert REGISTRY["both_views"].candidates(f, EP, random.Random(0)) == []
    f["cams"]["wrist"]["entities"] = []
    c, = REGISTRY["both_views"].candidates(f, EP, random.Random(0)); assert c.answer == "No object is visible in both views."


def test_ground1_ego_only_movable_objects_not_clipped():
    f = ego_frame(); w = f["cams"]["wrist"]["entities"]
    w.append(dict(_e("wooden_cabinet_1", [40, 60, 200, 120], "fixture")))           # a fixture, fully inside: never a target
    w[:] = [e for e in w if not (e["name"] == "wooden_cabinet_1" and e["visible_px"] == 0)]
    w.append(_e("glazed_rim_porcelain_ramekin_1", [0, 0, 60, 50]))                    # touches 2 borders (left + top)
    w.append(_e("white_bowl_1", [200, 100, 256, 150]))                                # touches 1 border: allowed
    for n in ("glazed_rim_porcelain_ramekin_1", "white_bowl_1"):
        f["cams"]["agentview"]["entities"].append(dict(_e(n, [10, 10, 20, 20]), visible_px=0, bbox_px=None, bbox_1000=None))
    keys = {c.key for c in REGISTRY["ground1_ego"].candidates(f, EP, random.Random(0))}
    assert "wooden_cabinet_1" not in keys and "glazed_rim_porcelain_ramekin_1" not in keys and "white_bowl_1" in keys
    assert {"plate_1", "cookies_1"} <= keys                                            # plate box touches 1 border (left): allowed
    w2 = {e["name"]: e for e in w}; assert all(w2[k]["kind"] == "object" for k in keys)


def test_gripper_and_ego_exist():
    f = ego_frame(); g, = REGISTRY["ground_gripper"].candidates(f, EP, random.Random(0))
    assert g.answer == f"The robot gripper is the object in {fmt_box(box_to_1000([90, 20, 140, 60], 256, 256))}." and g.targets[0]["noun"] == "robot gripper"
    cs = REGISTRY["yn_exist_ego"].candidates(f, EP, random.Random(0))
    yes = {c.values["noun"] for c in cs if c.answer == "Yes."}; no = {c.values["noun"]: c.subtype for c in cs if c.answer == "No."}
    assert yes == {"plate", "cookie box"} and no == {"wooden cabinet": "scene"}   # in the base view, 0 px in the wrist view (preferred)
    assert "black bowl" not in yes | set(no)


def test_prompt_id_and_pool_draws():
    f = ego_frame(); seen = Counter()
    for t, m in REGISTRY.items():
        for c in m.candidates(f, EP, random.Random(0)):
            for k in range(5):
                fmt = "two_view_intro" if t in EGO_TYPES else "one_view"
                r = record(EP, f, c, fmt, k, split="train", seed=1)
                pid = r["meta"]["prompt_id"]; assert pid.startswith(t + ":") and pid.rsplit(":", 1)[1].isdigit()
                seen[pid] += 1
                h = r["conversations"][0]["value"]; assert "{" not in h and h.split("<image>\n")[-1][:1].isupper()
                # the answer style is drawn per sample (independent of the wording unless it carries a style tag);
                # the canonical answer is kept for split 'canonical' and stays reachable through answers_alt
                assert r["conversations"][1]["value"] == c.answer or c.answer in r["answers_alt"]
                assert r["meta"]["answer_id"].startswith(t + ":") and r["meta"]["answer_style"] in ("sentence", "short", "explain", "conversational")
                assert r == record(EP, f, c, fmt, k, split="train", seed=1)           # seeded per sample
    assert len({p.split(":")[0] for p in seen}) == len(REGISTRY) and len(seen) > 3 * len(REGISTRY)
    c = REGISTRY["task_progress"].candidates(two_atom_frame("grasp", [True, False]), dict(EP, instruction="open the top drawer and put the plate on the cookie box"), random.Random(0))
    assert {x.sub for x in c} == {"task", "atom_state", "atom_put"}
    pid, q = wording([x for x in c if x.sub == "atom_state"][0], "heldout", random.Random(0))
    assert pid.startswith("task_progress:atom_state:h") and "opened" in q
    assert record(EP, f, REGISTRY["ground1"].candidates(f, EP, random.Random(0))[0], "two_view_intro", 0)["meta"]["prompt_id"] == "ground1:0"   # canonical


def test_article_correction_and_canonical_equals_pool_index0():
    c = [x for x in REGISTRY["yn_exist"].candidates(frame(), EP, random.Random(0)) if x.values["noun"] == "plate"][0]
    assert wording(c)[1] == "Is there a plate in {view}? Answer yes or no."
    assert prompts.fill("Is there a {noun} in {view}?", {"noun": "alphabet soup"}) == "Is there alphabet soup in {view}?"
    assert prompts.fill("Is there a {noun} in {view}?", {"noun": "ice"}).startswith("Is there an ice")
    for t, m in REGISTRY.items():
        for sub, can in ((getattr(m, "PROMPTS", None) or {None: m.PROMPT}).items()):
            assert prompts.choose(t, sub, can)[1] == can, t


def test_pool_fallback_and_schema(tmp_path):
    try:
        prompts.reset_cache(tmp_path)                         # no pool files at all
        c = REGISTRY["ground1"].candidates(frame(), EP, random.Random(0))[0]
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            pid, q = wording(c, "train", random.Random(0))
        assert pid == "ground1:0" and q == c.question and any("missing" in str(x.message) for x in w)
        with pytest.raises(FileNotFoundError):
            wording(c, "heldout", random.Random(0))
        (tmp_path / "ground1.json").write_text(json.dumps({"qtype": "ground1", "placeholders": ["noun", "view"],
                                                           "train": [REGISTRY["ground1"].PROMPT, "Find the {noun} in {view}."], "heldout": ["Box the {noun}."]}))
        prompts.reset_cache(tmp_path)
        got = Counter(wording(c, "train", random.Random(i))[0] for i in range(200)); assert set(got) == {"ground1:0", "ground1:1"} and min(got.values()) > 60
        assert wording(c, "heldout", random.Random(0)) == ("ground1:h0", "Box the plate.")
        (tmp_path / "ground1.json").write_text(json.dumps({"qtype": "ground1", "placeholders": ["noun"], "train": ["Where is {thing}?"], "heldout": ["x"]}))
        prompts.reset_cache(tmp_path)
        with pytest.raises(ValueError):
            wording(c, "train", random.Random(0))
    finally:
        prompts.reset_cache(prompts.Path(prompts.__file__).resolve().parents[3] / "prompts")


def test_left_wrist_view_names_and_image_pipeline():
    import numpy as np
    from libero_vl_generator.common import imaging
    f = ego_frame(); c = REGISTRY["ground1_ego"].candidates(f, EP, random.Random(0))[0]
    for fmt, phrase in (("two_view_intro", "the Left-Wrist View"), ("two_view_named", "the Left-Wrist View"), ("two_view_plain", "the second image")):
        h = record(EP, f, c, fmt, 0)["conversations"][0]["value"]; assert phrase in h and "Ego View" not in h
    for t, m in REGISTRY.items():                      # no wording (pool or canonical) hard-codes a view name
        for sub in (getattr(m, "PROMPTS", None) or {None: m.PROMPT}):
            for split in ("train", "heldout"):
                for w in (prompts.pool(t, sub, split) or []):
                    assert "Ego View" not in w and "Wrist View" not in w and "Base View" not in w, (t, w)
    rng = np.random.default_rng(0); img = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    out = imaging.apply(img); assert out.shape == img.shape and out.dtype == np.uint8 and not np.array_equal(out, img)
    from PIL import Image
    ref = np.asarray(Image.fromarray(img).resize((128, 128), Image.BILINEAR).resize((256, 256), Image.BILINEAR))
    assert np.array_equal(out, ref) and np.array_equal(imaging.apply(img, "native"), img)
    assert record(EP, dict(f, image_pipeline="r128_bilinear"), c, "two_view_intro", 0)["meta"]["image_pipeline"] == "r128_bilinear"


def test_interior_frames():
    T = 200; o = interior.order("episode_0000", T)
    assert sorted(o) == list(range(1, T)) and o == interior.order("episode_0000", T) != interior.order("episode_0001", T)
    sp = interior.spares("episode_0000", T); assert len(sp) == interior.N_SPARES and all(interior.far(t, [0, T]) for t in sp)
    captured = [0, sp[0] + 3, T]                              # a grasp next to the first spare invalidates it
    ch = interior.choose(sp, captured); assert len(ch) == 2 and sp[0] not in ch
    assert all(interior.far(t, captured) for t in ch) and abs(ch[0] - ch[1]) > interior.GAP
    hit = Counter(interior.choose(interior.spares(f"E{i}", 40), [0, 20, 40])[0] for i in range(2000))
    assert set(hit) <= {t for t in range(1, 40) if interior.far(t, [0, 20, 40])} and len(hit) == 18   # uniform support over valid frames


def test_gate_heldout_quota():
    eps = []
    for i in range(20):
        fc = [(ego_frame(k, t), None) for k, t in (("t0", 0), ("grasp", 30), ("interior", 50), ("final", 100))]
        eps.append((dict(EP, episode_id=f"E{i}"), [(fr, {q: m.candidates(fr, EP, random.Random(i)) for q, m in REGISTRY.items()}) for fr, _ in fc]))
    sel = select_gate(eps, random.Random(0), GATE_HELDOUT_QUOTA)
    assert Counter(c.qtype for _, _, c in sel) == Counter(GATE_HELDOUT_QUOTA)
    for ep, fr, c in sel[:20]:
        pid, q = wording(c, "heldout", random.Random(0)); assert ":h" in pid
