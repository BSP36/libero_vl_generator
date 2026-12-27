"""Question-wording pools in prompts/<qtype>.json. Pure data checks
(the loader tests at the end import common/prompts.py inside the test functions)."""
import json
import re
import string
from pathlib import Path

import pytest

PROMPTS = Path(__file__).resolve().parents[1] / "prompts"

CANONICAL = {
    "ground1": "Where is the {noun} in {view}? Please provide the bounding box in format (x1, y1, x2, y2).",
    "ground1_alt": "In {frame}, what is the position of the {noun}?",
    "groundN": "What are the bounding boxes for the {plural} in {view}?",
    "relation": "In {frame}, on which thing can I find the {noun}? Point out its position in form of bounding box.",
    "yn_pred": "Is the {x} {prep} the {y}? Answer yes or no.",
    "caption": "Provide a detailed description of everything in {view}.",
    "yn_exist": "Is there a {noun} in {view}? Answer yes or no.",
    "yn_left": "In {view}, is the {x} to the left of the {y}? Answer yes or no.",
    "ground_gripper": "Where is the robot gripper in {view}? Please provide the bounding box in format (x1, y1, x2, y2).",
    "ground1_ego": "Where is the {noun} in {view2}? Please provide the bounding box in format (x1, y1, x2, y2).",
    "yn_exist_ego": "Is the {noun} visible in {view2}? Answer yes or no.",
    "both_views": "Which objects are visible in both {view} and {view2}?",
    ("task_progress", "task"): "Has the task '{instr}' been completed? Answer yes or no.",
    ("task_progress", "atom_put"): "Has the {x} been put {prep} the {y}? Answer yes or no.",
    ("task_progress", "atom_state"): "Has the {region} been {state}? Answer yes or no.",
}
SIMPLE = [k for k in CANONICAL if isinstance(k, str)]
TP_SUB = ["task", "atom_put", "atom_state"]
MIN_TRAIN = 25                 # >= 25 train wordings per (type, sub), >= 5 heldout
MIN_HELD = 5
MIN_TAGGED = 4                 # style-tagged train wordings per (type, sub)
TAGS = ("short", "sentence", "explain")
MAX_PREFIX_SHARE = 0.4         # fraction of train wordings whose first 3 words are shared with another train wording
GROUNDING = {"ground1", "ground1_alt", "groundN", "relation", "ground_gripper", "ground1_ego"}
YESNO = {"yn_pred", "yn_exist", "yn_left", "yn_exist_ego", "task_progress"}
EGO = {"ground1_ego", "yn_exist_ego", "both_views"}
BASE_VIEW = {"ground1", "ground1_alt", "groundN", "relation", "caption", "yn_exist", "yn_left", "ground_gripper", "both_views"}
# placeholders that must occur in every wording of the (sub)pool
REQUIRED = {
    "ground1": {"noun"}, "ground1_alt": {"noun"}, "ground1_ego": {"noun", "view2"}, "yn_exist": {"noun"},
    "yn_exist_ego": {"noun", "view2"}, "relation": {"noun"}, "groundN": {"plural"},
    "yn_pred": {"x", "prep", "y"}, "yn_left": {"x", "y"}, "both_views": {"view", "view2"},
    ("task_progress", "task"): {"instr"}, ("task_progress", "atom_put"): {"x", "prep", "y"},
    ("task_progress", "atom_state"): {"region", "state"},
}
FORBIDDEN = ["json", "pixel", "<", ">", "system", "robot actions", "multiple views", "```", "**", "/no_cot", "cot>"]
HINT = re.compile(r"\(x1, y1, x2, y2\)|bounding box", re.I)
YN = re.compile(r"yes or no", re.I)
# A tagged wording must ask for its style in words; an untagged train wording must not ask for any style (else the
# answer drawn for it could contradict the question).
CUE = {"short": re.compile(r"\bonly\b|one word|\bjust (give|list|say)\b|\bbriefly\b|\bshort\b", re.I),
       "sentence": re.compile(r"full sentence|complete sentences|full sentences", re.I),
       "explain": re.compile(r"\bsay why\b|\bbriefly explain\b|say where it is|which part of the image|how many there are"
                             r"|\bdetail|few sentences|where (the objects|each object)|how they are arranged|\blayout\b", re.I)}
# explain tags only where the explain answer carries a fact (position / count / the reason behind yes or no)
EXPLAIN_OK = {"ground1", "ground1_alt", "ground1_ego", "ground_gripper", "groundN", "caption"} | YESNO


def load(q):
    return json.loads((PROMPTS / f"{q}.json").read_text())


def text(e):
    return e if isinstance(e, str) else e["text"]


def tag(e):
    return None if isinstance(e, str) else e["style"]


def raw_pools():
    """(key, placeholders, train entries, heldout entries): entries are strings or {"text", "style"}."""
    out = []
    for q in SIMPLE:
        d = load(q)
        out.append((q, d["placeholders"], d["train"], d["heldout"]))
    d = load("task_progress")
    for s in TP_SUB:
        out.append((("task_progress", s), d["placeholders"], d[f"train_{s}"], d[f"heldout_{s}"]))
    return out


def pools():
    """(key, placeholders, train, heldout) for every simple pool and every task_progress sub-pool (plain strings)."""
    return [(k, ph, [text(e) for e in tr], [text(e) for e in he]) for k, ph, tr, he in raw_pools()]


def norm(w):
    """Lower-cased words without punctuation (placeholders count as words): the near-duplicate key."""
    return re.sub(r"[^\w\s]", " ", w.lower()).split()


def fields(w):
    return {f for _, f, _, _ in string.Formatter().parse(w) if f is not None}


def qtype(key):
    return key if isinstance(key, str) else key[0]


def test_files_and_schema():
    files = {p.stem for p in PROMPTS.glob("*.json")}
    assert files == set(SIMPLE) | {"task_progress"}
    for q in SIMPLE:
        d = load(q)
        assert set(d) == {"qtype", "placeholders", "train", "heldout"} and d["qtype"] == q
    d = load("task_progress")
    assert set(d) == {"qtype", "placeholders"} | {f"{p}_{s}" for p in ("train", "heldout") for s in TP_SUB}
    assert d["qtype"] == "task_progress"


@pytest.mark.parametrize("key,ph,train,held", pools(), ids=lambda v: None)
def test_pool(key, ph, train, held):
    q = qtype(key)
    assert all(isinstance(w, str) and w == w.strip() and w for w in train + held)
    assert len(train) >= MIN_TRAIN and len(held) >= MIN_HELD, (key, len(train), len(held))
    assert train[0] == CANONICAL[key], key
    allw = train + held
    assert len(set(allw)) == len(allw), f"duplicate wording in {key}"
    for w in allw:
        f = fields(w)
        assert f <= set(ph), (key, w, f - set(ph))
        assert REQUIRED.get(key, set()) <= f, (key, w)
        if q in EGO:
            assert "view2" in f, (key, w)
        if q in BASE_VIEW:
            assert f & {"view", "frame"}, (key, w)
        if q in EGO - {"both_views"}:
            assert not f & {"view", "frame"}, (key, w)
        if q not in EGO:
            assert "view2" not in f, (key, w)          # only the ego types name the Left-Wrist View
        if q in GROUNDING:                             # the answer is a box, not a description
            assert not re.search(r"\bdescri(be|ption)\b(?! the position of)", w, re.I), (key, w)
        if q in YESNO:                                 # the answer is yes / no, not a choice
            assert not re.search(r"\bwhich (one|of)\b", w, re.I), (key, w)
        assert w.isascii() and "  " not in w, (key, w)
        low = w.lower()
        for bad in FORBIDDEN:
            assert bad not in low, (key, w, bad)
        assert not re.search(r"\bpoints\b|\b(a|the|one|single|center|centre) point\b|\bpoint to\b|\bkeypoint", low), (key, w)
        assert "\n" not in w
        assert len(re.findall(r"[.?!](?=\s|$)", w)) <= 2, (key, w)
        w.format(**{k: "x" for k in f})          # well-formed single-brace template
    for part in (train, held):
        if q in GROUNDING:
            assert 2 * sum(bool(HINT.search(w)) for w in part) >= len(part), key
        if q in YESNO:
            assert 2 * sum(bool(YN.search(w)) for w in part) >= len(part), key


def test_placeholders_declared_are_used():
    for key, ph, train, held in pools():
        used = set().union(*(fields(w) for w in train + held))
        if isinstance(key, str):
            assert used == set(ph), (key, set(ph) - used)
    d = load("task_progress")
    used = set().union(*(fields(text(w)) for k, v in d.items() if k not in ("qtype", "placeholders") for w in v))
    assert used == set(d["placeholders"])


def test_no_overlap_across_types_with_same_placeholders():
    seen = {}
    for key, _, train, held in pools():
        for w in train + held:
            assert w not in seen, (key, seen.get(w), w)
            seen[w] = key


def test_entry_schema_and_tags():
    for key, _, train, held in raw_pools():
        for i, e in enumerate(train + held):
            assert isinstance(e, str) or (isinstance(e, dict) and set(e) == {"text", "style"} and e["style"] in TAGS), (key, e)
        tagged = [e for e in train if tag(e)]
        assert len(tagged) >= MIN_TAGGED, (key, len(tagged))
        for e in train + held:
            w, t = text(e), tag(e)
            if t:
                assert CUE[t].search(w), f"{key}: a {t}-tagged wording must ask for that style: {w!r}"
                if t == "explain":
                    assert qtype(key) in EXPLAIN_OK, (key, w)
        for e in train:
            if not tag(e):
                hit = [s for s, rx in CUE.items() if rx.search(text(e))]
                assert not hit, f"{key}: untagged train wording asks for a style {hit}: {text(e)!r}"


def test_no_near_duplicates_and_varied_openings():
    for key, _, train, held in pools():
        keys = [" ".join(norm(w)) for w in train + held]
        dup = {k for k in keys if keys.count(k) > 1}
        assert not dup, (key, dup)
        pre = [tuple(norm(w)[:3]) for w in train]
        shared = sum(1 for p in pre if pre.count(p) > 1)
        assert shared / len(train) < MAX_PREFIX_SHARE, (key, shared, len(train))


def test_tagged_styles_have_answer_templates():
    """Integration check: a style a question forces must exist in prompts/answers/<qtype>.json
    (for every variant). Skipped for types whose answer pool is not written yet."""
    for key, _, train, held in raw_pools():
        q = qtype(key)
        p = PROMPTS / "answers" / f"{q}.json"
        want = {tag(e) for e in train + held if tag(e)}
        if not p.exists() or not want:
            continue
        a = json.loads(p.read_text())
        block = a.get("styles", {})
        if not isinstance(key, str) and key[1] in a.get("subs", {}):
            block = a["subs"][key[1]].get("styles") or block
        for st in want:
            pool = block.get(st)
            ok = bool(pool) and (all(pool.values()) if isinstance(pool, dict) else True)
            assert ok, f"{key}: questions force style {st!r} but prompts/answers/{q}.json has no {st} templates"


def _write(d, q, train, held, ph=("noun", "view")):
    (d / f"{q}.json").write_text(json.dumps({"qtype": q, "placeholders": list(ph), "train": train, "heldout": held}))


def test_loader_style_of_and_validation(tmp_path):
    from libero_vl_generator.common import prompts
    real = Path(prompts.__file__).resolve().parents[3] / "prompts"
    try:
        _write(tmp_path, "ground1", ["Where is the {noun} in {view}?", {"text": "Box the {noun} in {view}; reply with the box only.", "style": "short"}],
               ["Find the {noun}.", {"text": "Find the {noun} and say where it is.", "style": "explain"}])
        prompts.reset_cache(tmp_path)
        assert prompts.pool("ground1", None, "train") == ["Where is the {noun} in {view}?", "Box the {noun} in {view}; reply with the box only."]
        assert prompts.pool("ground1", None, "heldout")[1] == "Find the {noun} and say where it is."
        assert prompts.style_of("ground1", None, "ground1:0") is None
        assert prompts.style_of("ground1", None, "ground1:1") == "short"
        assert prompts.style_of("ground1", None, "ground1:h0") is None and prompts.style_of("ground1", None, "ground1:h1") == "explain"
        for bad in ("ground1:2", "ground1:h5"):
            with pytest.raises(IndexError):
                prompts.style_of("ground1", None, bad)
        for bad in ("ground1:x", "yn_pred:0", "ground1:task:0"):
            with pytest.raises(ValueError):
                prompts.style_of("ground1", None, bad)
        import random
        got = {prompts.choose("ground1", None, "Where is the {noun} in {view}?", "train", random.Random(i)) for i in range(50)}
        assert {t for _, t in got} == set(prompts.pool("ground1", None, "train"))         # choose() returns plain strings
        with pytest.warns(UserWarning, match="missing"):
            assert prompts.style_of("yn_pred", None, "yn_pred:3") is None                  # missing pool file -> None
        (tmp_path / "task_progress.json").write_text(json.dumps({"qtype": "task_progress", "placeholders": ["instr"],
            "train_task": ["Done '{instr}'?", {"text": "Done '{instr}'? Answer in one word.", "style": "short"}], "heldout_task": ["'{instr}' done?"]}))
        prompts.reset_cache(tmp_path)
        assert prompts.style_of("task_progress", "task", "task_progress:task:1") == "short"
        assert prompts.style_of("task_progress", "task", prompts.prompt_id("task_progress", "task", 0, "heldout")) is None
        bad_entries = [{"text": "A {noun} in {view}.", "style": "conversational"},     # not a question tag
                       {"text": "A {noun} in {view}.", "style": "short", "x": 1},      # extra key
                       {"text": "", "style": "short"}, {"style": "short"}, 3,
                       {"text": "A {thing} in {view}.", "style": "short"}]             # undeclared placeholder
        for e in bad_entries:
            _write(tmp_path, "ground1", ["Where is the {noun} in {view}?", e], ["Find the {noun}."])
            prompts.reset_cache(tmp_path)
            with pytest.raises(ValueError):
                prompts.pool("ground1", None, "train")
        _write(tmp_path, "ground1", [{"text": "Where is the {noun} in {view}?", "style": "short"}], ["Find the {noun}."])
        prompts.reset_cache(tmp_path)
        assert prompts.pool("ground1", None, "train") == ["Where is the {noun} in {view}?"]   # a tagged train[0] is allowed
        assert prompts.style_of("ground1", None, "ground1:0") == "short"
    finally:
        prompts.reset_cache(real)


def test_style_of_on_the_real_pools():
    from libero_vl_generator.common import prompts
    for key, _, train, held in raw_pools():
        q, sub = (key, None) if isinstance(key, str) else key
        for split, part in (("train", train), ("heldout", held)):
            assert prompts.pool(q, sub, split) == [text(e) for e in part]
            for i, e in enumerate(part):
                assert prompts.style_of(q, sub, prompts.prompt_id(q, sub, i, split)) == tag(e), (key, split, i)
