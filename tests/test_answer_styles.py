"""Answer-style pools of the non-yes/no types, slot facts, writer draw, counts metrics."""
import json
import random
import re
from collections import Counter

import pytest

from libero_vl_generator.common import answer_styles as A
from libero_vl_generator.common.prompts import fields, VIEW_KEYS
from libero_vl_generator.tasks import REGISTRY
from libero_vl_generator.tasks.base import VIEW
from libero_vl_generator.writers.jsonl import record
from libero_vl_generator.qa.tables import counts_md, skeleton

from test_templates import frame, EP, _e
from test_views_and_pools import ego_frame
from test_sources import gen_frame, GEP

FACT_TYPES = ("ground1", "ground1_ego", "ground_gripper", "groundN", "relation", "caption", "both_views")
EGO = {"ground1_ego", "both_views"}
SAMPLE = {"owner": "wooden cabinet", "noun": "black bowl", "plural": "black bowls", "b": "(100, 200, 300, 400)", "b_y": "(500, 600, 700, 800)",
          "pos": "in the upper-left part", "pos_y": "on the right side", "neighbour": "plate", "held": "the black bowl",
          "list": "- (1, 2, 3, 4),\n- (5, 6, 7, 8)", "boxes": "(1, 2, 3, 4) and (5, 6, 7, 8)", "boxes_c": "(1, 2, 3, 4), (5, 6, 7, 8)",
          "n": "two", "boxes_pos": "one at (1, 2, 3, 4) on the left side and one at (5, 6, 7, 8) near the centre", "prep": "in",
          "support": "top drawer of the wooden cabinet", "ground": "table", "a_surface": "a table", "surface": "table", "be": "are",
          "items": "a black bowl, a plate and a cookie box", "items_lr": "a black bowl, a plate and a cookie box", "rest": " The black bowl is on the plate.", "names": "the plate and the cookie box"}


@pytest.fixture(autouse=True)
def real_pools():
    A.reset_cache(A.Path(__file__).resolve().parents[1] / "prompts" / "answers")
    yield


def all_templates(qtype):
    d = A.load(qtype)
    for st, pool in d["styles"].items():
        for var, ts in (pool.items() if isinstance(pool, dict) else [(None, pool)]):
            for i, t in enumerate(ts):
                yield st, var, i, t


@pytest.mark.parametrize("qtype", FACT_TYPES)
def test_every_template_renders_and_follows_the_rules(qtype):
    d = A.load(qtype); assert d is not None and set(d["styles"]) == set(A.STYLES)
    per = Counter()
    for st, var, i, t in all_templates(qtype):
        per[(st, var)] += 1
        assert t.isascii() and "<cot" not in t and "`" not in t and "**" not in t and "#" not in t and "{{" not in t, t
        assert fields(t) <= set(d["placeholders"]) | set(VIEW_KEYS)
        assert "view2" not in fields(t) or qtype in EGO, t              # only the ego types may name the second view
        assert not re.search(r"json|pixel|point|x1|\[", t, re.I), t      # coordinates only as the given tuples
        for fmt in (("two_view_intro", "two_view_named", "two_view_plain") if qtype in EGO else ("two_view_intro", "two_view_named", "two_view_plain", "one_view")):
            if "view2" in fields(t) and "view2" not in VIEW[fmt]:
                continue
            out = A.render(t, SAMPLE).format(**VIEW[fmt])
            assert "{" not in out and "}" not in out and out.strip() == out, out
            body = out.replace(SAMPLE["rest"], "") if qtype == "caption" else out
            n_sent = len(re.findall(r"[.!?](\s|$)", body.replace("\n", " ")))
            assert 1 <= n_sent <= 2 or (st == "short" and n_sent == 0), (t, out)
            if qtype != "groundN" or not (st == "sentence" and i == 0):
                assert "\n" not in out and not out.startswith("- "), out   # no markdown; groundN keeps its list in sentence[0] only
    for (st, var), k in per.items():                                     # 5-8 per style (short: 1-2)
        lo, hi = (1, 2) if st == "short" else (3, 8) if qtype == "both_views" else (5, 8)
        assert lo <= k <= hi, (qtype, st, var, k)


def sample_candidates():
    """Every non-yes/no candidate of the synthetic frames (base, ego, generated containers, gripper holding an object)."""
    f_hold = ego_frame(); f_hold["held"] = "plate_1"
    f_one = ego_frame(); f_one["cams"]["wrist"]["entities"] = [e for e in f_one["cams"]["wrist"]["entities"] if e["name"] != "cookies_1"]
    f_none = ego_frame(); f_none["cams"]["wrist"]["entities"] = []
    frames = [(frame(), EP), (ego_frame(), EP), (f_hold, EP), (f_one, EP), (f_none, EP),
              (gen_frame([{"pred": "In", "args": ["milk_1", "basket_1_contain_region"], "value": True}]), GEP),
              (gen_frame([{"pred": "In", "args": ["milk_1", "wooden_cabinet_1_top_region"], "value": True}]), GEP)]
    out = []
    for f, ep in frames:
        for t in FACT_TYPES:
            out += [(f, ep, c) for c in REGISTRY[t].candidates(f, ep, random.Random(0))]
    return out


def test_sentence0_is_the_module_canonical_answer():
    seen = Counter()
    for f, ep, c in sample_candidates():
        t0 = A.templates(c.qtype, c.sub, c.variant, "sentence")[0]
        assert A.render(t0, {**c.values, **c.slots}) == c.answer, (c.qtype, t0, c.answer)
        assert fields(t0) <= A.slot_names(c.values, c.slots)          # the canonical template is always eligible
        seen[(c.qtype, c.variant)] += 1
    assert {q for q, _ in seen} == set(FACT_TYPES)
    assert {"support", "ground"} <= {v for q, v in seen if q == "relation"} <= {"support", "ground", "region"} and {v for q, v in seen if q == "both_views"} == {"none", "one", "list"}


def test_every_eligible_template_is_filled_by_real_candidates():
    for f, ep, c in sample_candidates():
        avail = A.slot_names(c.values, c.slots); vals = {**c.values, **{k: v for k, v in c.slots.items() if v is not None}}
        for st in A.STYLES:
            for t in A.eligible(c.qtype, c.sub, c.variant, st, avail, set(VIEW["two_view_intro"])):
                out = A.render(t, vals).format(**VIEW["two_view_intro"]); assert "{" not in out and ("None" not in out or "None" in t), out


def test_style_distribution_follows_the_weights():
    rng = random.Random(0); n = 2000; avail = set(SAMPLE)
    for qtype in ("ground1", "relation", "caption"):
        var = "support" if qtype == "relation" else None
        c = Counter(A.choose(qtype, None, var, rng, available=avail)[0] for _ in range(n))
        for st, w in A.WEIGHTS.items():
            assert abs(c[st] / n - w / 100) <= 0.05, (qtype, c)


def test_weights_override(tmp_path):
    d = {"qtype": "t", "placeholders": [], "styles": {s: ["A " + s + "."] for s in A.STYLES}, "weights": {"explain": 60, "short": 0}}
    (tmp_path / "t.json").write_text(json.dumps(d)); A.reset_cache(tmp_path)
    rng = random.Random(1); c = Counter(A.choose("t", None, None, rng)[0] for _ in range(2000))
    assert c["short"] == 0 and abs(c["explain"] / 2000 - 60 / 115) <= 0.05


def test_forced_style_and_fallback():
    rng = random.Random(3)
    for st in A.STYLES:
        assert all(A.choose("ground1", None, None, rng, forced=st, available=set(SAMPLE))[0] == st for _ in range(50))
    # explain needs pos or neighbour: without them the forced style falls back to the weighted draw over the others
    got = Counter(A.choose("ground1", None, None, rng, forced="explain", available={"noun", "b"})[0] for _ in range(200))
    assert got["explain"] == 0 and set(got) == {"sentence", "short", "conversational"}


def test_format_a_never_gets_view2_templates():
    rng = random.Random(4); va = set(VIEW["one_view"])
    for qtype in ("ground1_ego", "both_views"):
        for var in ((None,) if qtype == "ground1_ego" else ("none", "one", "list")):
            for _ in range(300):
                ch = A.choose(qtype, None, var, rng, available=set(SAMPLE), views=va)
                assert "view2" not in fields(ch[2])
    assert all("view2" not in fields(t) for t in A.eligible("both_views", None, "none", "explain", set(SAMPLE), va))


def test_position_phrase_and_neighbour():
    assert A.position_phrase([0, 0, 100, 100]) == "in the upper-left part" and A.position_phrase([450, 450, 550, 550]) == "near the centre"
    assert A.position_phrase([800, 400, 900, 600]) == "on the right side" and A.position_phrase([300, 0, 360, 100]) == "in the upper part"   # x centre 330: on a grid line -> row only
    assert A.position_phrase([300, 300, 360, 360]) is None                                                   # both axes on a grid line
    f = frame(); E = f["cams"]["agentview"]["entities"]; byn = {e["name"]: e for e in E}
    cnt = Counter(e["noun"] for e in E if not e["name"].startswith("__"))
    # plate [40,160,90,200] px, cookie box [100,140,135,175]: 10 px = 39/1000 apart, nothing links them -> 'near the cookie box'
    assert A.neighbour(f, byn["plate_1"], E, cnt) == "cookie box"
    f["contacts"]["plate_1"] = ["cookies_1"]; assert A.neighbour(f, byn["plate_1"], E, cnt) is None          # touching: not 'near'
    f = frame(); f["predicates"].append({"pred": "On", "args": ["plate_1", "cookies_1"], "value": True})
    assert A.neighbour(f, byn["plate_1"], E, cnt) is None                                                    # on it: not 'near'
    f = frame(); assert A.neighbour(f, byn["wooden_cabinet_1"], E, cnt) is None    # only the duplicated black bowls are close
    # movable objects only -- a fixture is never the target nor the neighbour
    f = frame(); near_fix = [_e("plate_1", [40, 160, 90, 200]), _e("flat_stove_1", [100, 140, 135, 175], "fixture")]
    assert A.neighbour(f, near_fix[0], near_fix, Counter({"plate": 1, "stove": 1})) is None
    assert A.neighbour(f, near_fix[1], near_fix, Counter({"plate": 1, "stove": 1})) is None
    assert A.neighbour(f, near_fix[0], [near_fix[0], _e("cookies_1", [100, 140, 135, 175])], Counter({"plate": 1, "cookie box": 1})) == "cookie box"
    far = [dict(_e("plate_1", [0, 0, 20, 20])), _e("cookies_1", [200, 200, 230, 230])]
    assert A.neighbour(frame(), far[0], far, cnt) is None


def test_writer_draws_styles_and_keeps_canonical():
    f = ego_frame(); c = REGISTRY["ground1"].candidates(f, EP, random.Random(0))[0]
    r = record(EP, f, c, "two_view_intro", 0)
    assert r["conversations"][1]["value"] == c.answer and r["answers_alt"] == c.answers_alt
    assert (r["meta"]["answer_style"], r["meta"]["answer_id"]) == ("sentence", "ground1:sentence:0")
    styles = Counter()
    for k in range(300):
        for t in FACT_TYPES:
            for cc in REGISTRY[t].candidates(f, EP, random.Random(0)):
                fmt = "two_view_plain" if t in EGO else "one_view"
                r = record(EP, f, cc, fmt, k, split="train", seed=7); a = r["conversations"][1]["value"]
                st, aid = r["meta"]["answer_style"], r["meta"]["answer_id"]; styles[st] += 1
                q, s2, i = aid.rsplit(":", 2); assert q == t and s2 == st
                tpl = A.templates(t, cc.sub, cc.variant, st)[int(i)]
                vals = {**cc.values, **{x: v for x, v in cc.slots.items() if v is not None}}
                want = A.render(tpl, vals).format(**VIEW[fmt]); assert a == want[:1].upper() + want[1:]
                assert a not in r["answers_alt"] and len(set(r["answers_alt"])) == len(r["answers_alt"])
                assert a == cc.answer or cc.answer in r["answers_alt"]
                assert (a[:1].isupper() or a[:1] == "(") and "{" not in a and not a.startswith("<cot")
                assert r == record(EP, f, cc, fmt, k, split="train", seed=7)     # seeded per sample
    assert set(styles) == set(A.STYLES)


def test_counts_md_reports_styles_and_skeletons():
    f = ego_frame(); recs = []
    for k in range(40):
        for t in FACT_TYPES + ("yn_pred",):
            for cc in REGISTRY[t].candidates(f, EP, random.Random(0)):
                recs.append(record(EP, f, cc, "two_view_intro", k, split="train", seed=1))
    md = counts_md(recs, "x")
    assert "answer style" in md and "skeletons" in md and "per 1k" in md and "grounded" in md
    assert skeleton("The bowl is at (1, 22, 333, 4).") == "The bowl is at (#, #, #, #)."


def test_forced_slots_answer_what_the_wording_asks():
    """'... and say which part of the image it is in' forces explain -> a template with {pos}; groundN explain -> {n}."""
    rng = random.Random(9)
    for q in ("ground1", "ground1_ego", "ground_gripper"):
        for _ in range(100):
            st, i, t = A.choose(q, None, None, rng, forced="explain", available=set(SAMPLE))
            assert st == "explain" and "pos" in fields(t)
    assert all("n" in fields(A.choose("groundN", None, "many", rng, forced="explain", available=set(SAMPLE))[2]) for _ in range(50))
    for v in ("support", "ground"):                         # relation short = the support (and its box) or the ground
        assert A.templates("relation", None, v, "short")
    for v in ("none", "one", "list"):
        assert A.templates("both_views", None, v, "short")
