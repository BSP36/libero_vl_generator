"""Answer-style pools of the yes/no types: prompts/answers/{yn_pred, task_progress,
yn_exist, yn_exist_ego, yn_left}.json."""
import random
import re

import pytest

from libero_vl_generator.common import answer_styles as A
from libero_vl_generator.common.prompts import fields, VIEW_KEYS
from libero_vl_generator.tasks import REGISTRY

from test_templates import frame, EP, two_atom_frame
from test_views_and_pools import ego_frame

# (qtype, sub) -> the content values a candidate always has (the rest of the placeholders are fact slots)
BLOCKS = {("yn_pred", None): {"x", "prep", "y"}, ("task_progress", "task"): {"instr"},
          ("task_progress", "atom_put"): {"x", "prep", "y"}, ("task_progress", "atom_state"): {"region", "state"},
          ("yn_exist", None): {"noun"}, ("yn_exist_ego", None): {"noun"}, ("yn_left", None): {"x", "y"}}
QTYPES = sorted({q for q, _ in BLOCKS})
DUMMY = {"x": "black bowl", "y": "plate", "prep": "on", "instr": "Put the black bowl on the plate", "region": "top drawer of the wooden cabinet",
         "state": "opened", "noun": "ketchup", "b": "(1, 2, 3, 4)", "b_x": "(1, 2, 3, 4)", "b_y": "(5, 6, 7, 8)", "where": "on the table",
         "done": "the black bowl is on the plate", "todo": "the black bowl still has to be put on the plate", "done_part": "the stove is turned on",
         "rest": "the stove still has to be turned on", "count": "two black bowls", "scene": "kitchen", "visible": "the plate and the stove",
         "visible2": "the plate", "scene_noun": "ketchup", "absent_noun": "ketchup"}
VIEWS = {"view": "the Base View", "frame": "the Base View", "view2": "the Left-Wrist View"}
HEDGES = re.compile(r"\b(I think|I believe|probably|maybe|perhaps|seems?|might|likely|possibly|appears to be)\b", re.I)


def all_templates():
    for (q, sub), vals in BLOCKS.items():
        for st in A.STYLES:
            for var in ("yes", "no"):
                for i, t in enumerate(A.templates(q, sub, var, st)):
                    yield q, sub, var, st, i, t, vals


def test_pools_load_with_declared_placeholders_and_weights():
    for q in QTYPES:
        d = A.load(q); assert d is not None and d["qtype"] == q
        assert set(d["placeholders"]) >= {p for (qq, _), v in BLOCKS.items() if qq == q for p in v}
        w = A.weights(q); assert (w["explain"] + w["conversational"]) / sum(w.values()) >= 0.5
    assert set(A.load("task_progress")["subs"]) == {"atom_put", "atom_state"}     # 'task' = the top-level styles


def test_every_style_and_variant_has_templates():
    """Forced styles (question tags: short / sentence / explain) need templates for both variants of every block; 5-8 templates
    per variant for sentence / explain / conversational; sentence[0] = the canonical 'Yes.' / 'No.'."""
    for (q, sub), vals in BLOCKS.items():
        for var in ("yes", "no"):
            for st in A.STYLES:
                ts = A.templates(q, sub, var, st); assert ts, (q, sub, var, st)
                if st != "short":
                    assert 4 <= len(ts) <= 8, (q, sub, var, st, len(ts))
            assert A.templates(q, sub, var, "sentence")[0] == ("Yes." if var == "yes" else "No.")
            assert A.choose(q, sub, var, None) == ("sentence", 0, "Yes." if var == "yes" else "No.")
            assert set(A.templates(q, sub, var, "short")) <= {"Yes.", "Yes", "No.", "No"}
            always = [t for t in A.templates(q, sub, var, "explain") if fields(t) - set(VIEW_KEYS) <= vals]
            assert always, (q, sub, var)                                       # a forced explain never falls back to a bare Yes / No
            st, _, t = A.choose(q, sub, var, random.Random(0), forced="explain", available=set(vals))
            assert st == "explain"


def test_templates_are_practical():
    for q, sub, var, st, i, t, vals in all_templates():
        assert t.startswith("Yes" if var == "yes" else "No"), (q, sub, var, t)
        assert t.isascii() and "\n" not in t and not HEDGES.search(t), t
        r = A.render(t, DUMMY, VIEWS)
        assert not re.search(r"[*#`_\[\]<>]", r), r                           # no markdown / tags
        assert "{" not in r and r[:1] in "YN"
        body = re.sub(r"\(\d+, \d+, \d+, \d+\)", "B", r)
        assert len(re.findall(r"[.?!](\s|$)", body)) <= 2, r                   # at most two sentences
        assert r.endswith((".", "Yes", "No")), r


def test_fact_bearing_share_with_all_slots():
    """>= 50 % of the weighted draws are explain / conversational and >= 50 % use a fact slot (all slots available)."""
    for (q, sub), vals in BLOCKS.items():
        avail = set(A.load(q)["placeholders"])
        for var in ("yes", "no"):
            rng = random.Random(f"{q}{sub}{var}"); style = slot = 0
            for _ in range(2000):
                st, _, t = A.choose(q, sub, var, rng, available=avail)
                style += st in ("explain", "conversational"); slot += bool(fields(t) - set(VIEW_KEYS) - vals)
            assert style >= 1000 and slot >= 1000, (q, sub, var, style, slot)


def test_candidates_carry_variant_and_slots_that_fill_the_templates():
    f = ego_frame(); ep = dict(EP, instruction="open the top drawer and put the plate on the cookie box")
    frames = [f, frame(), two_atom_frame("grasp", [True, False]), two_atom_frame("final", [True, True])]
    seen = set()
    for fr in frames:
        for q in QTYPES:
            for c in REGISTRY[q].candidates(fr, ep, random.Random(0)):
                assert c.variant in ("yes", "no") and c.answer == ("Yes." if c.variant == "yes" else "No.")
                assert all(v for v in c.slots.values()) and not set(c.slots) & set(c.values)
                assert set(c.slots) <= set(A.load(q)["placeholders"]), (q, c.slots)
                avail = set(c.values) | set(c.slots)
                for st in A.STYLES:
                    for t in A.templates(q, c.sub, c.variant, st):
                        if fields(t) - set(VIEW_KEYS) <= avail:
                            A.render(t, {**c.values, **c.slots}, VIEWS); seen.add((q, st))
    assert {(q, "explain") for q in QTYPES} <= seen


def test_task_progress_slot_answers():
    ep = dict(EP, instruction="open the top drawer and put the plate on the cookie box")
    cs = REGISTRY["task_progress"].candidates(two_atom_frame("grasp", [True, False]), ep, random.Random(0))
    task = [c for c in cs if c.sub == "task"][0]
    assert task.slots == {"todo": "the plate still has to be put on the cookie box", "done_part": "the top drawer of the wooden cabinet is open"}
    t = "No, {done_part}, but {todo}."
    assert t in A.templates("task_progress", "task", "no", "explain")
    assert A.render(t, {**task.values, **task.slots}) == ("No, the top drawer of the wooden cabinet is open, but the plate still has to be put "
                                                          "on the cookie box.")
    done = [c for c in REGISTRY["task_progress"].candidates(two_atom_frame("final", [True, True]), ep, random.Random(0)) if c.sub == "task"][0]
    assert done.variant == "yes" and done.slots["done"] == ("the top drawer of the wooden cabinet is open and the plate is on the cookie box")
