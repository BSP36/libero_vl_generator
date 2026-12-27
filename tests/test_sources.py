"""Episode sources (render/sources.py): the three kinds of episode-list entry, the list reader, fixture poses from a
recorded model description, fixture pinning; container / drawer vocabulary on synthetic frames (no simulator)."""
import json
import random

import numpy as np
import pytest

from libero_vl_generator.render import sources as S
from libero_vl_generator.render.sim_replay import pin_fixtures
from libero_vl_generator.tasks import REGISTRY
from libero_vl_generator.writers.jsonl import record

from test_templates import _e, EP

TASK = "MY_SCENE_put_the_white_bowl_in_the_basket"
BDDL = """(define (problem LIBERO_Kitchen_Tabletop_Manipulation)
  (:domain robosuite)
  (:language put the white bowl in the basket)
  (:regions )
  (:fixtures kitchen_table - kitchen_table wooden_cabinet_1 - wooden_cabinet)
  (:objects white_bowl_1 - white_bowl basket_1 - basket)
  (:obj_of_interest white_bowl_1)
  (:init (On white_bowl_1 kitchen_table_white_bowl_1_init_region))
  (:goal (And (In white_bowl_1 basket_1_contain_region)))
)
"""
XML = """<mujoco model="base"><worldbody>
  <body name="table" pos="0 0 0.9"/>
  <body name="wooden_cabinet_1_main" pos="0.1 -0.2 0.905" quat="0.7 0 0 0.7"><body name="inner" pos="9 9 9"/></body>
  <body name="white_bowl_1_main" pos="0 0 1"><joint type="free"/></body>
</worldbody></mujoco>"""


@pytest.fixture
def files(tmp_path):
    d = tmp_path / "my_suite"; d.mkdir()
    bddl = d / f"{TASK}.bddl"; bddl.write_text(BDDL)
    npz = tmp_path / "ep0.npz"
    np.savez(npz, init_state=np.full(5, 7.0), actions=np.full((4, 7), 0.5, np.float32), state=np.arange(4 * 8, dtype=float).reshape(4, 8),
             fixture_names=np.array(["wooden_cabinet_1"]), fixture_pos=np.zeros((1, 3)), fixture_quat=np.array([[1.0, 0, 0, 0]]))
    return bddl, npz


def test_npz_entry(files):
    bddl, npz = files
    ep = S.load_episode({"bddl": str(bddl), "npz": str(npz), "meta": {"seed": 3}})
    assert ep.episode_id == f"my_suite__{TASK}__ep0" and ep.suite == "my_suite" and ep.task_name == TASK and ep.demo == "ep0"
    assert ep.task_id == f"my_suite/{TASK}" and ep.instruction == "put the white bowl in the basket"        # BDDL :language
    assert np.all(ep.init_state == 7.0) and ep.actions.dtype == np.float32 and ep.actions.shape == (4, 7)
    assert list(ep.fixture_poses) == ["wooden_cabinet_1"] and ep.settle_steps == 0 and ep.source == "npz"
    assert ep.ref_ee.shape == (3, 3) and np.array_equal(ep.ref_ee[0], [8.0, 9.0, 10.0])      # state[t + 1] = after action t
    assert ep.extra["meta"] == {"seed": 3}
    assert S.load_episode({"bddl": str(bddl), "npz": str(npz), "episode_id": "x1", "suite": "s", "settle_steps": 10}).settle_steps == 10


def test_npz_without_actions_and_instruction_mismatch(files, tmp_path):
    bddl, npz = files
    only = tmp_path / "init_only.npz"; np.savez(only, init_state=np.zeros(5))
    ep = S.load_episode({"bddl": str(bddl), "npz": str(only)})
    assert ep.actions.shape == (0, 7) and ep.fixture_poses is None and ep.ref_ee is None and ep.settle_steps == 10
    with pytest.raises(ValueError):
        S.load_episode({"bddl": str(bddl), "npz": str(npz), "instruction": "open the drawer"})
    with pytest.raises(KeyError):
        bad = tmp_path / "bad.npz"; np.savez(bad, actions=np.zeros((2, 7))); S.load_episode({"bddl": str(bddl), "npz": str(bad)})
    with pytest.raises(FileNotFoundError):
        S.load_episode({"bddl": str(tmp_path / "missing.bddl"), "npz": str(npz)})


def test_hdf5_entry(files, tmp_path):
    h5py = pytest.importorskip("h5py")
    bddl, _ = files
    fn = tmp_path / "demo.hdf5"
    with h5py.File(fn, "w") as f:
        d = f.create_group("data/demo_3")
        d["states"] = np.arange(6 * 5, dtype=float).reshape(6, 5); d["actions"] = np.ones((6, 7)); d["obs/ee_pos"] = np.zeros((6, 3))
        d.attrs["model_file"] = XML
    ep = S.load_episode({"bddl": str(bddl), "hdf5": str(fn), "demo": "demo_3"})
    assert ep.episode_id == f"my_suite__{TASK}__demo_3" and ep.source == "hdf5" and ep.settle_steps == 0
    assert np.array_equal(ep.init_state, np.arange(5.0)) and ep.actions.shape == (6, 7) and ep.ref_ee.shape == (6, 3)
    assert set(ep.fixture_poses) == {"table", "wooden_cabinet_1_main", "white_bowl_1_main"}                 # top-level bodies only
    assert np.allclose(ep.fixture_poses["wooden_cabinet_1_main"][0], [0.1, -0.2, 0.905]) and np.allclose(ep.fixture_poses["table"][1], [1, 0, 0, 0])
    assert S.load_episode({"bddl": str(bddl), "hdf5": str(fn), "demo": "demo_3", "pin_fixtures": False}).fixture_poses is None


def test_init_file_entry(files, tmp_path):
    bddl, _ = files
    fn = tmp_path / "states.npy"; np.save(fn, np.arange(3 * 5, dtype=float).reshape(3, 5))
    ep = S.load_episode({"bddl": str(bddl), "init_file": str(fn), "index": 2})
    assert ep.episode_id == f"my_suite__{TASK}__init002" and ep.source == "init" and ep.actions.shape == (0, 7) and ep.settle_steps == 10
    assert np.array_equal(ep.init_state, np.arange(10.0, 15.0))
    with pytest.raises(IndexError):
        S.load_episode({"bddl": str(bddl), "init_file": str(fn), "index": 5})


def test_episode_list(files, tmp_path):
    bddl, npz = files
    lst = tmp_path / "l.jsonl"
    e = {"bddl": f"my_suite/{bddl.name}", "npz": "ep0.npz"}                           # relative to the list file
    lst.write_text(json.dumps(e) + "\n# comment\n" + json.dumps(dict(e, episode_id="second")) + "\n")
    ents = S.read_episode_list(lst)
    assert len(ents) == 2 and ents[0]["bddl"] == str(bddl) and S.load_episode(ents[1]).episode_id == "second"
    lst.write_text(json.dumps(e) + "\n" + json.dumps(e) + "\n")
    with pytest.raises(ValueError):
        S.read_episode_list(lst)
    lst.write_text(json.dumps(dict(e, episode_id="a/b")) + "\n")
    with pytest.raises(ValueError):
        S.read_episode_list(lst)


class _Model:
    body_names = ["world", "table", "wooden_cabinet_1_main", "flat_stove_1_main", "plate_1_main", "robot0_base"]
    nbody = 6

    def __init__(self):
        self.body_pos = np.zeros((6, 3)); self.body_quat = np.tile([1.0, 0, 0, 0], (6, 1))
        self.body_jntnum = np.array([0, 0, 0, 0, 1, 0]); self.body_dofnum = np.array([0, 0, 0, 0, 6, 0])

    def body_id2name(self, i):
        return self.body_names[i]

    def body_name2id(self, n):
        return self.body_names.index(n)


class _Env:
    def __init__(self):
        self.sim = type("Sim", (), {"model": _Model()})()


def test_pin_fixtures_matches_fixture_bodies_only():
    env = _Env(); p = (np.array([1.0, 2.0, 3.0]), np.array([0.0, 0, 0, 1]))
    done = pin_fixtures(env, {"wooden_cabinet_1": p, "flat_stove_1_main": p, "plate_1_main": p, "robot0_base": p, "unknown_9": p})
    assert set(done) == {"wooden_cabinet_1_main", "flat_stove_1_main"}                 # BDDL name -> '<name>_main'; objects / robot / unknown ignored
    m = env.sim.model
    assert np.array_equal(m.body_pos[2], [1, 2, 3]) and np.array_equal(m.body_quat[3], [0, 0, 0, 1]) and not m.body_pos[4].any() and not m.body_pos[5].any()
    with pytest.raises(RuntimeError):
        pin_fixtures(_Env(), {"unknown_9": p})


ENTS = ["white_bowl_1", "milk_1", "basket_1", "wooden_cabinet_1", "microwave_1", "wooden_two_layer_shelf_1", "desk_caddy_1"]
GEP = {"episode_id": f"my_suite__{TASK}__ep0", "suite": "my_suite", "task_id": TASK, "task_name": TASK, "demo": "ep0", "bddl": "x.bddl",
       "instruction": "put the white bowl in the basket", "entities": ENTS, "objects": ENTS[:3],
       "source": "npz", "source_extra": {"meta": {"generator": "my_planner", "seed": 3}}}


def gen_frame(preds, goal=None, truth=None):
    ents = [_e("white_bowl_1", [100, 120, 130, 150]), _e("milk_1", [20, 120, 40, 160]), _e("basket_1", [150, 140, 200, 190]),
            _e("wooden_cabinet_1", [200, 60, 256, 200], "fixture"), _e("microwave_1", [0, 40, 60, 100], "fixture"),
            _e("wooden_two_layer_shelf_1", [60, 20, 120, 90], "fixture"), _e("desk_caddy_1", [130, 200, 190, 240], "fixture")]
    return {"frame": 0, "kind": "t0", "cams": {"agentview": {"image": "f0000_agentview.png", "entities": ents}, "wrist": {"image": "f0000_wrist.png", "entities": []}},
            "predicates": preds, "contacts": {"white_bowl_1": ["wooden_cabinet_1"], "milk_1": ["microwave_1"], "basket_1": ["__table__"]},
            "goal": goal or [["In", "white_bowl_1", "basket_1_contain_region"]], "goal_truth": truth or [False], "success": False, "held": None}


@pytest.mark.parametrize("region,owner,answer", [
    ("wooden_cabinet_1_top_region", "wooden_cabinet_1", "In the top drawer of the wooden cabinet; the wooden cabinet is at"),
    ("microwave_1_heating_region", "microwave_1", "In the microwave, which is at"),
    ("wooden_two_layer_shelf_1_bottom_region", "wooden_two_layer_shelf_1", "On the bottom layer of the wooden shelf; the wooden shelf is at"),
    ("wooden_two_layer_shelf_1_top_side", "wooden_two_layer_shelf_1", "On the top of the wooden shelf; the wooden shelf is at"),
    ("desk_caddy_1_left_contain_region", "desk_caddy_1", "In the left compartment of the desk caddy; the desk caddy is at"),
    ("basket_1_contain_region", "basket_1", "In the basket, which is at"),
])
def test_relation_on_furniture_and_containers(region, owner, answer):
    f = gen_frame([{"pred": "In", "args": ["milk_1", region], "value": True}])
    rel = {c.key: c for c in REGISTRY["relation"].candidates(f, GEP, random.Random(0))}
    c = rel["milk_1"]
    assert c.subtype == "support" and c.answer.startswith(answer) and c.targets[1]["entity"] == owner
    yn = {c.question for c in REGISTRY["yn_pred"].candidates(f, GEP, random.Random(0))}
    assert any(q.startswith("Is the milk") and answer.replace(";", ",").split(",")[0].split(" ", 1)[1].lower() in q.lower() for q in yn), yn


def test_task_progress_atoms_skip_table_goal_regions():
    goal = [["Open", "wooden_cabinet_1_top_region"], ["On", "white_bowl_1", "kitchen_table_white_bowl_1_goal_region"], ["In", "milk_1", "basket_1_contain_region"]]
    f = gen_frame([], goal, [True, False, False])
    qs = {c.question: c.answer for c in REGISTRY["task_progress"].candidates(f, GEP, random.Random(0)) if c.subtype == "atom"}
    assert qs == {"Has the top drawer of the wooden cabinet been opened? Answer yes or no.": "Yes.",
                  "Has the milk been put in the basket? Answer yes or no.": "No."}


def test_records_carry_the_source_name_and_the_episode_meta():
    f = gen_frame([{"pred": "In", "args": ["milk_1", "basket_1_contain_region"], "value": True}])
    c = REGISTRY["ground1"].candidates(f, GEP, random.Random(0))[0]
    r = record(GEP, f, c, "two_view_intro", 0, split="train")
    assert r["source"] == "libero_vl" and r["meta"]["episode_meta"] == {"generator": "my_planner", "seed": 3}
    assert "# Left-Wrist View" in r["conversations"][0]["value"] and r["conversations"][0]["from"] == "human" and len(r["conversations"]) == 2
    assert "episode_meta" not in record(EP, f, c, "two_view_intro", 0)["meta"]
    assert record(GEP, f, c, "two_view_intro", 0, source="my_gate")["source"] == "my_gate"
