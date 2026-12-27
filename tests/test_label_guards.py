"""Rules that keep answers true on frames where LIBERO's positional predicates run ahead of the picture."""
import importlib.util
import random
from pathlib import Path
from types import SimpleNamespace

import pytest

from libero_vl_generator.common import facts as F
from libero_vl_generator.common import profile
from libero_vl_generator.common.lex import LIBERO_OBJECT_POOL
from libero_vl_generator.render import sources
from libero_vl_generator.render.sim_replay import Scene
from libero_vl_generator.tasks import REGISTRY

from test_templates import frame, EP, two_atom_frame

ROOT = Path(__file__).resolve().parents[1]


def cands(qtype, f, ep=EP):
    return REGISTRY[qtype].candidates(f, ep, random.Random(0))


def plate_on_box(contacts):
    """The plate is 'On' the cookie box by position; `contacts` says what it actually touches."""
    f = frame("final")
    f["predicates"] = [{"pred": "On", "args": ["plate_1", "cookies_1"], "value": True}]
    f["contacts"] = {"akita_black_bowl_1": ["__table__"], "akita_black_bowl_2": ["wooden_cabinet_1"], "cookies_1": ["__table__"], "plate_1": contacts}
    return f


def test_resting_follows_contacts_down_to_the_scene():
    con = {"a": ["__table__"], "b": ["a"], "c": ["__gripper__"], "d": ["c"], "e": [], "f": ["__robot__", "wooden_cabinet_1"]}
    got = {x: F.resting({"contacts": con}, x) for x in con}
    assert got == {"a": True, "b": True, "c": False, "d": False, "e": False, "f": True}


def test_carried_needs_the_gripper_and_nothing_but_the_robot():
    s = SimpleNamespace(objects=["a", "b", "c", "d"])
    con = {"a": ["__gripper__"], "b": ["__gripper__", "__table__"], "c": ["__robot__"], "d": ["__gripper__", "__robot__"]}
    assert Scene.carried(s, con) == ["a", "d"]


@pytest.mark.parametrize("contacts,stated", [(["cookies_1"], True), ([], False), (["__gripper__"], False)])
def test_a_support_is_stated_only_for_an_object_that_rests(contacts, stated):
    f = plate_on_box(contacts)
    rel = [c for c in cands("relation", f) if "plate" in c.question and "cookie box" in c.answer]
    yes = [c for c in cands("yn_pred", f) if "plate" in c.question and "cookie box" in c.question and c.answer == "Yes."]
    assert bool(rel) == stated and bool(yes) == stated


def test_held_object_is_no_subject_of_relation():
    f = plate_on_box(["cookies_1"]); f["held"] = "plate_1"
    assert not [c for c in cands("relation", f) if "the plate" in c.question]


def test_task_is_not_called_complete_while_the_object_is_in_the_air():
    f = frame("final", success=True)
    f["contacts"]["akita_black_bowl_1"] = ["plate_1"]
    assert [c for c in cands("task_progress", f) if c.answer == "Yes."]
    f["contacts"]["akita_black_bowl_1"] = []
    assert not [c for c in cands("task_progress", f) if c.answer == "Yes."]
    f["contacts"]["akita_black_bowl_1"] = ["__gripper__"]; f["held"] = "akita_black_bowl_1"
    assert not [c for c in cands("task_progress", f) if c.answer == "Yes."]


def test_a_state_that_held_from_the_start_is_not_asked_about():
    f = two_atom_frame("grasp", [True, False])
    q = lambda ep: [c.question for c in cands("task_progress", f, ep)]
    assert any("been opened" in x for x in q(dict(EP, goal_truth_t0=[False, False])))
    assert not any("been opened" in x for x in q(dict(EP, goal_truth_t0=[True, False])))


def test_caption_names_each_support_and_skips_frames_with_objects_in_the_air():
    f = frame()
    (c,) = cands("caption", f)
    assert "One black bowl is on the cookie box." in c.answer and c.answer.count("One black bowl is on the cookie box.") == 1
    f["contacts"]["plate_1"] = []
    assert cands("caption", f) == []


def test_absent_object_pool_has_no_furniture():
    assert not {"stove", "wooden cabinet", "white cabinet", "microwave", "wooden shelf"} & set(LIBERO_OBJECT_POOL)
    assert "dish rack" not in LIBERO_OBJECT_POOL and "black bowl" in LIBERO_OBJECT_POOL


def test_failure_reason_and_profile_and_language_checks(tmp_path):
    spec = importlib.util.spec_from_file_location("build_vl", ROOT / "scripts" / "build_vl.py"); m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m._with_reason({"PASS": False, "done": False, "capture_identical": False})["error"] == "the two replays differ"
    assert m._with_reason({"PASS": False, "done": False, "capture_identical": True})["error"] == "goal not reached"
    with pytest.raises(ValueError):
        profile.validate({"formats": {"one": {"share": 1, "prefix": "<image>\n", "view": "the image"}}, "forbidden_answer_prefixes": ["("]})
    for i, text in enumerate(["(define (problem x))", "(:language )", "(:language put the {view} away)"]):
        p = tmp_path / f"{i}.bddl"; p.write_text(text)
        with pytest.raises(ValueError):
            sources.bddl_language(p)
    p = tmp_path / "ok.bddl"; p.write_text("(:language put the bowl on the plate)")
    assert sources.bddl_language(p) == "put the bowl on the plate"
