"""Output profiles (common/profile.py): the built-in profile equals its json file; another profile changes the prompt
prefix, the view phrases, the box text, the box hint of the questions, the record keys and the answer guard."""
import json
import random
from pathlib import Path

import pytest

from libero_vl_generator.common import profile
from libero_vl_generator.tasks import REGISTRY
from libero_vl_generator.tasks.select import assign_formats, format_share
from libero_vl_generator.writers.jsonl import record, write

from test_templates import frame, EP

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def generic():
    profile.use("generic_messages")
    yield profile.ACTIVE
    profile.use(None)


def test_builtin_profile_is_the_shipped_file():
    assert json.load(open(ROOT / "configs/profiles/xiaomi_robotics.json")) == profile.BUILTIN
    assert profile.ACTIVE["name"] == "xiaomi_robotics" and profile.canonical() == "two_view_intro" and list(profile.PREFIX) == ["two_view_intro", "two_view_named", "two_view_plain", "one_view"]
    assert profile.box_text([1, 20, 300, 1000]) == "(1, 20, 300, 1000)"
    for p in sorted((ROOT / "configs/profiles").glob("*.json")):
        profile.validate(json.load(open(p)))


def test_default_guard_rejects_the_action_marker():
    with pytest.raises(ValueError):
        profile.check_answer(" <cot>move</cot>")
    profile.check_answer("The plate is at (1, 2, 3, 4).")


def test_other_profile_changes_every_model_specific_piece(generic, tmp_path):
    f = frame(); rng = random.Random(0)
    c = REGISTRY["ground1"].candidates(f, EP, rng)[0]
    assert "[" in c.answer and "(" not in c.answer                                    # box text of the answer
    r = record(EP, f, c, "two", 0)
    q = r["conversations"][0]["value"]
    assert q.startswith("<image>\n<image>\n") and "the first image" in q and "(x1, y1, x2, y2)" not in q and len(r["images"]) == 2
    assert "[x1, y1, x2, y2]" in q                                                    # the canonical ground1 wording names the format
    assert len(record(EP, f, c, "one", 0)["images"]) == 1
    ego = REGISTRY["ground1_ego"].candidates(f, EP, rng)
    if ego:
        with pytest.raises(ValueError):
            record(EP, f, ego[0], "one", 0)                                           # wrist-view type in a one-image format
    assert set(format_share("ground1_ego")) == {"two"} and set(format_share("ground1")) == {"two", "one"}
    profile.check_answer("<cot>")                                                      # no forbidden prefix in this profile
    write(tmp_path / "s.jsonl", [r])
    out = json.loads((tmp_path / "s.jsonl").read_text())
    assert out["messages"] == [{"role": "user", "content": q}, {"role": "assistant", "content": r["conversations"][1]["value"]}]
    assert "conversations" not in out and out["meta"] == r["meta"]
    assert profile.turns(out) == (q, r["conversations"][1]["value"]) and profile.question_of(out) == q[len("<image>\n<image>\n"):]


def test_box_scale_and_bad_profiles():
    try:
        profile.use({"formats": {"x": {"share": 1, "prefix": "<image>\n", "view": "the image"}}, "box": {"scale": 1, "decimals": 3, "template": "<box>{x1} {y1} {x2} {y2}</box>", "hint": "<box>x1 y1 x2 y2</box>"}})
        assert profile.box_text([0, 500, 250, 1000]) == "<box>0.000 0.500 0.250 1.000</box>" and not profile.has_two_view()
        assert profile.IMAGES["x"] == ["base"] and profile.ACTIVE["record"]["messages"] == "conversations"
    finally:
        profile.use(None)
    for bad in ({}, {"formats": {"x": {"share": 1, "prefix": "", "view": "v", "images": ["wrist"]}}},
                {"formats": {"x": {"share": 1, "prefix": "", "view": "v", "view2": "w", "images": ["base"]}}},
                {"formats": {"x": {"share": 1, "prefix": "", "view": "v"}}, "box": {"template": "{a}", "hint": "a"}},
                {"formats": {"x": {"share": 1, "prefix": "", "view": "v"}}, "box": {"template": "[{x1} {y1} {x2} {y2}]"}},       # no hint
                {"formats": {"x": {"share": 1, "prefix": "", "view": "v"}}, "box": {"scale": 1}},                               # no decimals
                {"formats": {"x": {"share": 1, "prefix": "", "view": "v"}, "y": {"share": 0, "prefix": "", "view": "v", "view2": "w"}}}):
        with pytest.raises(ValueError):
            profile.validate(bad)


def test_format_mix_follows_the_profile(generic):
    class C:
        def __init__(self, t):
            self.qtype = t
    sel = [(None, None, C("ground1"))] * 100 + [(None, None, C("ground1_ego"))] * 20
    fm = assign_formats(sel, random.Random(0))
    assert set(fm[100:]) == {"two"} and 15 <= fm[:100].count("one") <= 25


def test_box_text_with_braces_or_letters_and_one_image_first():
    """A JSON-like box template, a template that starts with a letter, and a profile whose first format has one image."""
    two = {"share": 0.5, "prefix": "<image>\n<image>\n", "view": "the first image", "view2": "the second image"}
    one = {"share": 0.5, "prefix": "<image>\n", "view": "the image"}
    f = frame(); rng = random.Random(0)
    try:
        profile.use({"formats": {"one": one, "two": two}, "box": {"template": '{"bbox_2d": [{x1}, {y1}, {x2}, {y2}]}', "hint": '{"bbox_2d": [x1, y1, x2, y2]}'}})
        for c in REGISTRY["ground1"].candidates(f, EP, rng):
            for fmt in ("one", "two"):
                for k in range(8):
                    r = record(EP, f, c, fmt, k, split="train", seed=k)
                    q, a = r["conversations"][0]["value"], r["conversations"][1]["value"]
                    assert '{"bbox_2d": [' in a and "{view" not in q + a and "{frame" not in q + a, (q, a)
        profile.use({"formats": {"one": one}, "box": {"template": "box({x1},{y1},{x2},{y2})", "hint": "box(x1,y1,x2,y2)"}})
        c = REGISTRY["ground1"].candidates(f, EP, rng)[0]
        answers = {record(EP, f, c, "one", 0, split="train", seed=k)["conversations"][1]["value"] for k in range(40)}
        assert not any("Box(" in a for a in answers) and any(a.startswith("box(") for a in answers), answers
    finally:
        profile.use(None)
