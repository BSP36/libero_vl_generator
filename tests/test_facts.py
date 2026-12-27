"""common/facts.py: fact slots of the grounded yes/no answers, on synthetic frames."""
import random

import pytest

from libero_vl_generator.common import facts as F
from libero_vl_generator.tasks import REGISTRY

from test_templates import frame, EP, _e, two_atom_frame

# ------------------------------------------------------------------ synthetic
def test_support_rules_synthetic():
    f = frame()
    assert F.where(f, EP, "plate_1") == "on the table"                         # contacts == [table]
    assert F.where(f, EP, "akita_black_bowl_1") == "on the cookie box"          # true On predicate with a unique support
    assert F.where(f, EP, "cookies_1") is None                                 # touches the table AND a bowl, no true predicate: not 'on the table'
    assert F.where(f, EP, "akita_black_bowl_2") is None                        # touches the cabinet, no predicate: unknown
    f["held"] = "plate_1"; f["contacts"]["plate_1"] = ["__gripper__"]
    assert F.support_of(f, EP, "plate_1")[:2] == ("in", "the robot gripper")
    f["contacts"]["plate_1"] = ["__table__"]                                   # 'held' without a gripper contact: unknown
    assert F.where(f, EP, "plate_1") is None


def test_support_prefers_container_and_needs_a_unique_owner():
    f = frame(); ents = EP["entities"]
    f["predicates"] += [{"pred": "In", "args": ["plate_1", "wooden_cabinet_1_top_region"], "value": True},
                        {"pred": "On", "args": ["plate_1", "wooden_cabinet_1"], "value": True}]
    assert F.where(f, EP, "plate_1") == "in the top drawer of the wooden cabinet"
    f["predicates"] = [{"pred": "On", "args": ["cookies_1", "akita_black_bowl_1"], "value": True}]   # two black bowls in the scene
    assert F.where(f, EP, "cookies_1") is None


def test_phrase_groups_decide_by_the_spoken_preposition():
    ep = dict(EP, entities=EP["entities"] + ["flat_stove_1", "basket_1"])
    f = frame(); f["cams"]["agentview"]["entities"] += [_e("flat_stove_1", [10, 10, 60, 60], "fixture"), _e("basket_1", [60, 10, 100, 60], "fixture")]
    f["predicates"] = [{"pred": "On", "args": ["plate_1", "flat_stove_1"], "value": False},
                       {"pred": "On", "args": ["plate_1", "flat_stove_1_cook_region"], "value": True},
                       {"pred": "In", "args": ["cookies_1", "basket_1_contain_region"], "value": True},
                       {"pred": "On", "args": ["cookies_1", "basket_1_contain_region"], "value": False},
                       {"pred": "In", "args": ["plate_1", "basket_1_contain_region"], "value": False},
                       {"pred": "On", "args": ["plate_1", "basket_1_contain_region"], "value": True}]
    g = F.phrase_truths(f, ep)
    assert g[("plate_1", "on", "stove")]["value"] is True                       # On(stove) False but On(cook region) True
    assert g[("cookies_1", "in", "basket")]["value"] is True
    assert g[("plate_1", "in", "basket")]["value"] is None                      # In False, On True: ambiguous
    assert F.where(f, ep, "plate_1") is None                                   # an ambiguous group makes the support unknown
    qs = {c.question: c.answer for c in REGISTRY["yn_pred"].candidates(f, ep, random.Random(0))}
    assert qs["Is the plate on the stove? Answer yes or no."] == "Yes." and "Is the plate in the basket? Answer yes or no." not in qs
    # relation / caption use the same rule (base.best_support): the plate's basket group is ambiguous ->
    # no support statement; the cookie box's 'in the basket' group is decided by In -> 'in the basket'
    from libero_vl_generator.tasks.base import best_support
    assert best_support(f, "plate_1", ep["entities"]) is None
    bs = best_support(f, "cookies_1", ep["entities"])
    assert bs[:3] == ("in", "basket_1", "basket") and bs[3]["pred"] == "In" and bs[3]["args"] == ["cookies_1", "basket_1_contain_region"]
    f["predicates"] = [{"pred": "On", "args": ["plate_1", "flat_stove_1"], "value": False},
                       {"pred": "On", "args": ["plate_1", "flat_stove_1_cook_region"], "value": True}]
    assert best_support(f, "plate_1", ep["entities"])[:3] == ("on", "flat_stove_1", "stove")
    rel = {c.key: c for c in REGISTRY["relation"].candidates(f, ep, random.Random(0))}
    assert rel["plate_1"].answer.startswith("On the stove, which is at (")
    f["predicates"] = [{"pred": "On", "args": ["cookies_1", "akita_black_bowl_1"], "value": False},
                       {"pred": "On", "args": ["cookies_1", "akita_black_bowl_2"], "value": True}]      # same-noun group: owner = deciding one
    assert best_support(f, "cookies_1", ep["entities"])[:3] == ("on", "akita_black_bowl_2", "black bowl")
    assert F.phrase_truths(f, ep)[("cookies_1", "on", "black bowl")]["owner"] == "akita_black_bowl_2"


def test_where_unless_never_restates_the_asked_relation():
    ep = dict(EP, entities=EP["entities"] + ["flat_stove_1"])
    f = frame(); f["cams"]["agentview"]["entities"].append(_e("flat_stove_1", [10, 10, 60, 60], "fixture"))
    f["predicates"] = [{"pred": "On", "args": ["plate_1", "flat_stove_1_cook_region"], "value": True}]
    assert F.where(f, ep, "plate_1") == "on the stove"
    assert F.where_unless(f, ep, "plate_1", "on", "stove") is None
    assert F.where_unless(f, ep, "plate_1", "in", "basket") == "on the stove"


def test_goal_atoms_and_left_right_synthetic():
    ep = dict(EP, instruction="open the top drawer and put the plate on the cookie box")
    f = two_atom_frame("grasp", [True, False])
    assert F.done_atoms(f, ep) == ["the top drawer of the wooden cabinet is open"]
    assert F.unmet_atoms(f, ep) == ["the plate still has to be put on the cookie box"]
    assert F.unmet_atoms(f, ep, skip=1) == []
    f["goal"][1] = ["on", "akita_black_bowl_1", "plate_1"]                     # two black bowls: the whole list is unknown
    assert F.done_atoms(f, ep) is None and F.unmet_atoms(f, ep) is None
    f = frame()
    assert F.left_right(f, "plate_1", "wooden_cabinet_1") == "left" and F.left_right(f, "wooden_cabinet_1", "plate_1") == "right"
    assert F.left_right(f, "akita_black_bowl_1", "cookies_1") is None          # centres 23/1000 apart: no claim


def test_visible_lists_and_scene_kind(tmp_path):
    f = frame()
    assert F.visible_nouns(f) == ["the plate", "the two black bowls", "the cookie box", "the wooden cabinet"]   # left -> right
    f["cams"]["wrist"]["entities"] = [_e("akita_black_bowl_2", [10, 10, 40, 40]), _e("plate_1", [100, 10, 140, 40])]
    assert F.visible_list(f, "wrist") == "a black bowl and the plate"           # one of two bowls: never 'the black bowl'
    b = tmp_path / "KITCHEN_SCENE3_x.bddl"
    b.write_text("(define (problem LIBERO_Kitchen_Tabletop_Manipulation)\n (:fixtures kitchen_table - kitchen_table)")
    assert F.scene_kind({"bddl": str(b), "task_name": "KITCHEN_SCENE3_x"}) == "kitchen"
    s = tmp_path / "STUDY_SCENE1_x.bddl"; s.write_text("(define (problem LIBERO_Study_Tabletop_Manipulation)\n (:fixtures study_table - study_table)")
    assert F.scene_kind({"bddl": str(s), "task_name": s.stem}) == "study"
    g = tmp_path / "put_the_bowl.bddl"; g.write_text("(define (problem LIBERO_Tabletop_Manipulation)\n (:fixtures main_table - table)")
    assert F.scene_kind({"bddl": str(g), "task_name": "put_the_bowl"}) is None
    c = tmp_path / "LIVING_ROOM_SCENE2_x.bddl"; c.write_text("(define (problem LIBERO_Kitchen_Tabletop_Manipulation)")
    assert F.scene_kind({"bddl": str(c), "task_name": c.stem}) is None          # sources disagree: unsure
    assert F.scene_kind(EP) is None                                             # unreadable bddl, no scene token


