"""Question / answer templates on a synthetic frame record (no simulator)."""
import random
import re

from libero_vl_generator.common.lex import noun, plural, counted
from libero_vl_generator.common.predicates import region_phrase, atom_phrase
from libero_vl_generator.tasks import REGISTRY
from collections import Counter

from libero_vl_generator.tasks.select import select, assign_formats, select_gate, TARGET_SHARE, FORMAT_SHARE, GATE_QUOTA
from libero_vl_generator.writers.jsonl import record, PREFIX

HEAD_INTRO = PREFIX["two_view_intro"]

ENTS = ["akita_black_bowl_1", "akita_black_bowl_2", "plate_1", "cookies_1", "wooden_cabinet_1"]


def _e(name, box, kind="object"):
    from libero_vl_generator.common.coords import box_to_1000
    return {"name": name, "noun": noun(name), "kind": kind, "visible_px": (box[2] - box[0]) * (box[3] - box[1]), "bbox_px": box,
            "bbox_1000": box_to_1000(box, 256, 256), "touches_border": False, "robot_px_in_box": 0}


def frame(kind="t0", success=False):
    ents = [_e("akita_black_bowl_1", [100, 120, 130, 150]), _e("akita_black_bowl_2", [180, 100, 210, 130]), _e("plate_1", [40, 160, 90, 200]),
            _e("cookies_1", [100, 140, 135, 175]), _e("wooden_cabinet_1", [200, 90, 256, 200], "fixture"),
            {"name": "__robot__", "visible_px": 5000, "bbox_px": [60, 0, 160, 120], "bbox_1000": [0, 0, 1, 1]}]
    cam = {"image": "f0000_agentview.png", "entities": ents}
    return {"frame": 0, "kind": kind, "cams": {"agentview": cam, "wrist": {"image": "f0000_wrist.png", "entities": []}},
            "predicates": [{"pred": "On", "args": ["akita_black_bowl_1", "cookies_1"], "value": True},
                           {"pred": "On", "args": ["plate_1", "cookies_1"], "value": False},
                           {"pred": "In", "args": ["akita_black_bowl_1", "wooden_cabinet_1_top_region"], "value": False}],
            "contacts": {"akita_black_bowl_1": ["cookies_1"], "plate_1": ["__table__"], "cookies_1": ["__table__", "akita_black_bowl_1"], "akita_black_bowl_2": ["wooden_cabinet_1"]},
            "goal": [["on", "akita_black_bowl_1", "plate_1"]], "goal_truth": [success], "success": success, "held": None}


EP = {"episode_id": "episode_0000", "suite": "libero_spatial", "task_id": "libero_spatial/x", "task_name": "x", "demo": "demo_0", "bddl": "x.bddl",
      "instruction": "pick up the black bowl on the cookie box and place it on the plate", "entities": ENTS, "objects": ENTS[:4]}


def test_lex_and_regions():
    assert noun("glazed_rim_porcelain_ramekin_1") == "ramekin" and plural("black bowl") == "black bowls" and plural("box") == "boxes"
    assert counted("black bowl", 2) == "two black bowls" and counted("ramekin", 1) == "a ramekin"
    assert region_phrase("wooden_cabinet_1_top_region", ENTS) == "top drawer of the wooden cabinet"
    assert atom_phrase(["on", "akita_black_bowl_1", "plate_1"], ENTS) == "Put the black bowl on the plate."


def test_every_type_answers_in_canonical_form():
    rng = random.Random(0); f = frame()
    c = {t: m.candidates(f, EP, rng) for t, m in REGISTRY.items()}
    assert c["ground1"][0].answer == "The plate is the object in (156, 625, 352, 781)."
    assert c["groundN"][0].answer.startswith("The black bowls are found in the following regions:\n- (391,")      # sorted by x1
    rel = {x.key: x.answer for x in c["relation"]}
    assert "akita_black_bowl_1" not in rel and rel["plate_1"] == "On the table."     # two black bowls: ambiguous noun, not asked
    assert "Is the plate on the cookie box? Answer yes or no." in {x.question for x in c["yn_pred"]}
    assert {x.answer for x in c["yn_pred"]} <= {"Yes.", "No."}
    assert c["task_progress"][0].answer == "No." and "'Pick up the black bowl" in c["task_progress"][0].question
    assert c["caption"][0].answer.startswith("A robot arm is above a table. On the table there are")
    for cs in c.values():
        for x in cs:
            assert not x.answer.lstrip().startswith("<cot") and "bbox_2d" not in x.answer and "<|box" not in x.answer
            assert not re.search(r"\d+\.\d+", x.answer)          # integer coordinates only
            assert x.answer not in x.answers_alt


def test_prompt_formats_and_no_system_turn():
    rng = random.Random(0); f = frame(); cand = REGISTRY["ground1"].candidates(f, EP, rng)[0]
    r = record(EP, f, cand, "two_view_intro", 0)
    h = r["conversations"][0]["value"]
    assert h.startswith(HEAD_INTRO) and h.count("<image>") == 2 == len(r["images"]) and "in the Base View?" in h
    # the exact head of the VLA prompt
    assert HEAD_INTRO == "The following observations are captured from multiple views.\n# Base View\n<image>\n# Left-Wrist View\n<image>\n"
    assert "Ego View" not in h and r["source"] == "libero_vl"
    assert r["meta"]["coords_view"] == "agentview" and r["meta"]["init_state"].endswith("episode.npz") and r["meta"]["prompt_format"] == "two_view_intro"
    b2 = record(EP, f, cand, "two_view_named", 0); b1 = record(EP, f, cand, "two_view_plain", 0); a = record(EP, f, cand, "one_view", 0)
    assert b2["conversations"][0]["value"].startswith("# Base View\n<image>\n# Left-Wrist View\n<image>\nWhere is") and "multiple views" not in b2["conversations"][0]["value"]
    assert b1["conversations"][0]["value"].startswith("<image>\n<image>\nWhere is") and "in the first image?" in b1["conversations"][0]["value"]
    assert a["conversations"][0]["value"].startswith("<image>\nWhere is") and "in the image?" in a["conversations"][0]["value"] and len(a["images"]) == 1
    for x in (r, b2, b1, a):
        assert [t["from"] for t in x["conversations"]] == ["human", "gpt"]          # never a system role
        assert x["format"] == x["meta"]["prompt_format"] and x["conversations"][0]["value"].count("<image>") == len(x["images"])


def two_atom_frame(kind, truth):
    f = frame(kind, success=all(truth))
    f["goal"] = [["open", "wooden_cabinet_1_top_region"], ["on", "plate_1", "cookies_1"]]; f["goal_truth"] = truth
    return f


def test_task_progress_atoms():
    ep = dict(EP, instruction="open the top drawer and put the plate on the cookie box")
    cs = REGISTRY["task_progress"].candidates(two_atom_frame("grasp", [True, False]), ep, random.Random(0))
    q = {c.question: c.answer for c in cs}
    assert q["Has the top drawer of the wooden cabinet been opened? Answer yes or no."] == "Yes."
    assert q["Has the plate been put on the cookie box? Answer yes or no."] == "No."
    assert {c.subtype for c in cs} == {"task", "atom"}
    f = two_atom_frame("t0", [False, False]); f["goal"][1] = ["on", "akita_black_bowl_1", "plate_1"]      # two black bowls: not asked
    assert not any("black bowl" in c.question for c in REGISTRY["task_progress"].candidates(f, ep, random.Random(0)))


def _episodes(n, rng):
    eps = []
    for i in range(n):
        kinds = [("t0", 0, [False, False]), ("grasp", 30, [True, False]), ("place", 60, [True, False]), ("final", 100, [True, True])]
        fc = []
        for k, t, tr in kinds:
            f = dict(two_atom_frame(k, tr), frame=t)
            fc.append((f, {q: m.candidates(f, EP, rng) for q, m in REGISTRY.items()}))
        eps.append((dict(EP, episode_id=f"E{i}"), fc))
    return eps


def test_selector_budget_rules_and_balance():
    rng = random.Random(1); eps = _episodes(40, rng)
    sel = select(eps, random.Random(0))
    per_fr, per_ep, g1 = {}, {}, {}
    for ep, fr, c in sel:
        per_fr.setdefault((ep["episode_id"], fr["frame"]), []).append(c.qtype)
        per_ep.setdefault(ep["episode_id"], []).append(c.qtype)
        if c.qtype == "ground1":
            g1.setdefault(ep["episode_id"], []).append(c.key)
    assert all(len(v) == len(set(v)) and 1 <= len(v) <= 4 for v in per_fr.values())       # 3-4 per frame, no type twice
    for v in per_ep.values():
        cnt = Counter(v); assert cnt["ground1"] <= 5 and cnt["ground1_ego"] <= 3 and 8 <= len(v) <= 16   # 4 near-identical frames: distinct Q/A run out first
    rel = Counter(c.subtype for _, _, c in sel if c.qtype == "relation"); assert rel["ground"] <= 2 * sum(rel.values()) / 3 + 1, rel  
    qa = Counter((ep["episode_id"], c.qtype, c.question, c.answer) for ep, _, c in sel); assert max(qa.values()) == 1   # no repeated Q/A
    assert all(len(k) == len(set(k)) for k in g1.values())                                  # ground1 twice = different objects
    kinds = Counter(fr["kind"] for _, fr, _ in sel); assert kinds["place"] + kinds["final"] > 0 and "mid" not in kinds
    for t in ("yn_pred", "task_progress"):
        yn = Counter(c.answer_yn for _, _, c in sel if c.qtype == t); assert abs(yn["yes"] - yn["no"]) <= 2, (t, yn)
    minor = sum(c.qtype in ("yn_exist", "yn_left") for _, _, c in sel); assert minor <= 0.05 * len(sel) + 1
    fm = Counter(assign_formats(sel, random.Random(0)))
    assert all(abs(fm[f] - FORMAT_SHARE[f] * len(sel)) <= 2 + 0.02 * len(sel) for f in FORMAT_SHARE), fm   # stratified per type


def test_default_gate_is_grounding_and_yes_no():
    rng = random.Random(2); sel = select_gate(_episodes(20, rng), random.Random(0))
    assert {c.qtype for _, _, c in sel} <= set(GATE_QUOTA) and len(sel) == sum(GATE_QUOTA.values())
    for t in ("yn_exist", "yn_left", "yn_pred"):
        yn = Counter(c.answer_yn for _, _, c in sel if c.qtype == t); assert abs(yn["yes"] - yn["no"]) <= 1, (t, yn)
