"""Open-loop replay in a freshly built LIBERO environment, with frame capture (docs/data_format.md). The ONLY module that
builds, resets, sets or steps a simulator.

The environment is built from the episode's BDDL file (libero `OffScreenRenderEnv`), reset, the episode's fixture poses
are pinned (when it has them), the initial state is set and the episode's settle steps (zero actions) are run; then the stored actions
are stepped one by one until the last one or until the environment reports the goal (`done`). `CapturePolicy` only
returns the stored actions; at the frames it is asked to capture it READS the simulator (offscreen render of RGB +
segmentation, body poses, contacts, BDDL predicates) and never steps, resets or sets it. The terminal frame is read after
the loop returned (the environment then holds the post-step state of the last executed action). Every episode with
actions is replayed a second time without any capture, on the same fixture poses: PASS = the goal is reached within the
sequence and the end-effector path of the capture run is bit-identical to the plain run (capture does not perturb);
the deviation from the source's reference path is reported and, when a tolerance is given, required to stay within it.
An episode without actions (BDDL + initial state only) yields the single frame 0 and passes by definition.

Frame convention: frame t = the observation BEFORE action t (frame 0 = after reset, pinned fixtures, init_state and the
settle steps); the terminal frame has index = the number of executed actions."""
from __future__ import annotations

import itertools
import json
import os
from pathlib import Path

import numpy as np

from ..common import seg as segm
from ..common import interior
from ..common import imaging
from ..common.coords import box_to_1000, project_upright, point_to_1000
from ..common.facts import resting
from ..common.lex import noun, category
from ..common.predicates import is_table_region, owner

SIZE = 256
CAMERAS = {"agentview": "agentview", "wrist": "robot0_eye_in_hand"}
LIFT_M = 0.02          # grasp frame: an object raised >= 2 cm above its frame-0 height, near the gripper, and carried (Scene.carried) ...
NEAR_EEF_M = 0.08      # ... within 8 cm (xy) of the end effector ...
CLOSE_STEPS = 3        # ... after >= 3 consecutive closing commands
OPEN_STEPS = 3         # place frame: after the grasp, >= 3 consecutive opening commands (release) ...
PLACE_AWAY_M = 0.06    # ... then the first frame with the released object >= 6 cm from the eef ...
PLACE_STILL_M = 0.001  # ... and moving < 1 mm per step (settled); captured anyway PLACE_MAX_WAIT frames after the release
PLACE_MAX_WAIT = 40
ROBOT, GRIPPER, TABLE, FLOOR = "__robot__", "__gripper__", "__table__", "__floor__"


def _body_entity_map(m, ents: list[str]) -> np.ndarray:
    """body id -> index into ents + [ROBOT, GRIPPER, TABLE] (-1 = none), by walking up the body tree (longest prefix)."""
    allnames = ents + [ROBOT, GRIPPER, TABLE, FLOOR]
    out = np.full(m.nbody, -1, np.int16)
    for bid in range(m.nbody):
        b = bid
        while b > 0:
            bn = m.body_id2name(b) or ""
            hit = [e for e in ents if bn == e or bn.startswith(e + "_")]
            if hit:
                out[bid] = ents.index(max(hit, key=len)); break
            if bn.startswith("gripper0"):
                out[bid] = allnames.index(GRIPPER); break
            if bn.startswith(("robot0", "mount0")):
                out[bid] = allnames.index(ROBOT); break
            if "table" in bn:
                out[bid] = allnames.index(TABLE); break
            if bn == "floor":                      # libero_object scenes stand on the floor arena, not a table
                out[bid] = allnames.index(FLOOR); break
            b = m.body_parentid[b]
    return out


class Scene:
    """Read-only view of a LIBERO environment: entity tables, renders, predicates."""

    def __init__(self, env):
        self.env = env
        self.refresh()

    @property
    def sim(self):
        return self.env.sim          # a reset rebuilds the MjSim: never cache it

    @property
    def ie(self):
        return self.env.env

    def refresh(self) -> None:
        """(Re)build the entity tables from the CURRENT compiled model (call after every reset, i.e. at frame 0)."""
        m = self.sim.model
        self.objects = list(self.ie.objects_dict.keys()); self.fixtures = list(self.ie.fixtures_dict.keys())
        self.ents = self.objects + self.fixtures
        self.allnames = self.ents + [ROBOT, GRIPPER, TABLE, FLOOR]
        self.body2ent = _body_entity_map(m, self.ents)
        self.geom2ent = self.body2ent[np.asarray(m.geom_bodyid)].astype(np.int16)
        self.regions = [k for k in self.ie.object_states_dict.keys() if k not in self.ents]
        self.goal = [list(a) for a in self.ie.parsed_problem["goal_state"]]
        self.root_body = {e: (e + "_main" if (e + "_main") in m.body_names else e) for e in self.ents if (e + "_main") in m.body_names or e in m.body_names}

    def render(self, cam: str):
        from robosuite.utils.camera_utils import get_camera_transform_matrix
        # IMAGE ORIENTATION: [::-1, ::-1] is the LIBERO policy convention (the raw render turned by 180 degrees). The raw
        # render is upside down, so a true upright image would be [::-1] only: what is stored is the MIRROR IMAGE of the
        # scene. Boxes and image-space words (left / right) are computed on this stored image and are consistent with it,
        # but "left" / "right" in a LIBERO instruction or region name can point to the other side of the picture.
        rgb = np.ascontiguousarray(self.sim.render(width=SIZE, height=SIZE, camera_name=cam)[::-1, ::-1])
        seg = np.ascontiguousarray(self.sim.render(width=SIZE, height=SIZE, camera_name=cam, segmentation=True)[::-1, ::-1])
        M = get_camera_transform_matrix(self.sim, cam, SIZE, SIZE)
        lab, bx = segm.entity_boxes(seg, self.geom2ent, len(self.allnames))
        return rgb, lab, bx, M

    def poses(self) -> dict:
        d = self.sim.data; m = self.sim.model
        return {e: {"pos": np.asarray(d.body_xpos[m.body_name2id(b)]).round(5).tolist(), "quat": np.asarray(d.body_xquat[m.body_name2id(b)]).round(5).tolist()}
                for e, b in self.root_body.items()}

    def contacts(self) -> dict[str, list[str]]:
        d = self.sim.data; m = self.sim.model; out = {e: set() for e in self.objects}
        for i in range(d.ncon):
            c = d.contact[i]
            a, b = int(self.geom2ent[c.geom1]), int(self.geom2ent[c.geom2])
            for x, y in ((a, b), (b, a)):
                if 0 <= x < len(self.objects) and y >= 0 and y != x:
                    out[self.allnames[x]].add(self.allnames[y])
        return {k: sorted(v) for k, v in out.items()}

    def carried(self, contacts: dict | None = None) -> list[str]:
        """Objects the gripper carries: they touch the gripper and nothing but the robot. An object that is only nudged,
        or that already rests on something while the fingers are still around it, is not carried."""
        contacts = self.contacts() if contacts is None else contacts
        return [o for o in self.objects if GRIPPER in contacts.get(o, []) and not set(contacts[o]) - {GRIPPER, ROBOT}]

    def _pred(self, atom) -> bool | None:
        try:
            return bool(self.ie._eval_predicate(atom))
        except Exception:  # noqa: BLE001  (predicate undefined for this pair)
            return None

    def predicates(self) -> list[dict]:
        out = []
        for x, y in itertools.permutations(self.ents, 2):
            if x in self.objects:
                v = self._pred(["on", x, y])
                if v is not None:
                    out.append({"pred": "On", "args": [x, y], "value": v})
        for x in self.objects:
            for r in self.regions:
                if is_table_region(r) or owner(r, self.ents) in (None, x):
                    continue
                for pr, key in (("in", "In"), ("on", "On")):          # On(x, region) e.g. moka pot on flat_stove_1_cook_region
                    v = self._pred([pr, x, r])
                    if v is not None:
                        out.append({"pred": key, "args": [x, r], "value": v})
        return out

    def goal_truth(self) -> list[bool | None]:
        return [self._pred(a) for a in self.goal]

    def success(self) -> bool:
        return bool(self.ie._check_success())


class CapturePolicy:
    """Returns the stored actions; logs light per-frame state from the observation and
    captures full frames (via `on_capture(kind, t, obs, held)`) at frame 0, at the first grasp, after the first place
    (the grasped object released and settled), when no grasp has been seen by mid-episode at T // 2 ('mid', the
    fallback second frame of push / turn / open-only tasks), and at the seeded spare interior candidates
    (`common/interior.py`, kind 'interior') unless another frame was captured within interior.GAP steps before.
    Capturing only READS the simulator."""

    def __init__(self, actions: np.ndarray, scene: Scene, on_capture, episode_id: str | None = None):
        self.a = np.asarray(actions, np.float64); self.scene = scene; self.on_capture = on_capture
        self.spare_order = interior.spares(episode_id, len(self.a)) if episode_id and len(self.a) > 1 else []; self.spares = set(self.spare_order)
        self.captured = []; self.spare_taken = []      # non-interior captured frames; spare frames rendered
        self.t = 0; self.eef, self.grip, self.obj = [], [], []; self.z0 = None; self.grasp = None
        self.release = None; self.place = None; self.mid = None

    def _cap(self, kind, t, obs, held) -> None:
        self.captured.append(t); self.on_capture(kind, t, obs, held)

    def reset(self, instruction: str = "", seed: int | None = None) -> None:
        self.t = 0

    def get_action(self, obs: dict) -> np.ndarray:
        t = self.t; objs = self.scene.objects; T = len(self.a)
        eef = np.asarray(obs["robot0_eef_pos"], float); P = np.array([obs[o + "_pos"] for o in objs], float)
        self.eef.append(eef.copy()); self.grip.append(np.asarray(obs["robot0_gripper_qpos"], float).copy()); self.obj.append(P.copy())
        if t == 0:
            self.scene.refresh(); self.z0 = P[:, 2].copy(); self._cap("t0", t, obs, None)
        elif self.grasp is None and t >= CLOSE_STEPS and np.all(self.a[t - CLOSE_STEPS:t, 6] > 0):
            lifted = (P[:, 2] - self.z0 >= LIFT_M) & (np.linalg.norm(P[:, :2] - eef[:2], axis=1) <= NEAR_EEF_M)
            if lifted.any():                     # raised near the gripper is not enough (a nudged neighbour): it must be carried
                g = set(self.scene.carried()); lifted &= np.array([o in g for o in objs], bool)
            if lifted.any():
                k = int(np.argmax(np.where(lifted, P[:, 2] - self.z0, -1)))
                tc = t
                while tc > 0 and self.a[tc - 1, 6] > 0:
                    tc -= 1
                self.grasp = {"frame": t, "object": objs[k], "close_frame": tc, "k": k}
                self._cap("grasp", t, obs, objs[k])
        elif self.grasp is not None and self.place is None:
            k = self.grasp["k"]
            if self.release is None and t - self.grasp["frame"] >= OPEN_STEPS and np.all(self.a[t - OPEN_STEPS:t, 6] < 0):
                self.release = t
            if self.release is not None:
                away = float(np.linalg.norm(P[k] - eef)) >= PLACE_AWAY_M
                still = len(self.obj) >= 2 and float(np.linalg.norm(P[k] - self.obj[-2][k])) < PLACE_STILL_M
                if (away and still) or t - self.release >= PLACE_MAX_WAIT:
                    self.place = {"frame": t, "object": objs[k], "release_frame": self.release}
                    self._cap("place", t, obs, None)
        if self.grasp is None and self.mid is None and t == T // 2 and t > 0:
            self.mid = {"frame": t}
            self._cap("mid", t, obs, None)
        if t in self.spares and self.captured[-1:] != [t] and interior.far(t, self.captured):
            self.on_capture("interior", t, obs, self.grasp["object"] if self.grasp is not None else None); self.spare_taken.append(t)
        act = self.a[t] if t < T else np.zeros(self.a.shape[1])
        self.t += 1
        return act.copy()


def snapshot(scene: Scene, kind: str, t: int, out_dir: Path, eid: str, held: str | None, pipeline: str = imaging.DEFAULT,
             closing: bool = True) -> dict:
    """Render both cameras, extract boxes / predicates / contacts / poses; write PNG (through the image pipeline, docs/data_format.md)
    + label maps (of the 256 px render); return the frame record. `held` of the record is decided here, on every frame,
    from the contacts (Scene.carried); the argument only says which object to prefer if two qualify."""
    contacts = scene.contacts(); g = scene.carried(contacts) if closing else []     # an open gripper holds nothing: an object that
    # leaves the opening fingers, or a pushed one that hops off the table, touches only the robot for a frame
    held = held if held in g else (g[0] if g else None)
    from PIL import Image
    rec = {"episode_id": eid, "frame": t, "kind": kind, "size": [SIZE, SIZE], "flip": "180 (im[::-1, ::-1])",
           "image_pipeline": pipeline, "cams": {}}
    d = scene.sim.data
    eef = np.asarray(d.site_xpos[scene.sim.model.site_name2id("gripper0_grip_site")], float)
    for key, cam in CAMERAS.items():
        rgb, lab, bx, M = scene.render(cam)
        stem = f"f{t:04d}_{key}"
        Image.fromarray(imaging.apply(rgb, pipeline)).save(out_dir / f"{stem}.png"); np.save(out_dir / f"{stem}_label.npy", lab)
        ents = []
        robot_idx = [scene.allnames.index(ROBOT), scene.allnames.index(GRIPPER)]
        for i, name in enumerate(scene.allnames):
            npx, box = bx[i]
            e = {"name": name, "visible_px": npx, "bbox_px": box}
            if name in scene.ents:
                e.update({"category": category(name), "noun": noun(name), "kind": "object" if name in scene.objects else "fixture"})
            if box is not None:
                x1, y1, x2, y2 = box
                e["bbox_1000"] = box_to_1000(box, SIZE, SIZE)
                e["touches_border"] = bool(x1 == 0 or y1 == 0 or x2 == SIZE or y2 == SIZE)
                sub = lab[y1:y2, x1:x2]
                e["robot_px_in_box"] = int(np.isin(sub, robot_idx).sum())        # occlusion indicator (arm / gripper inside the box)
            ents.append(e)
        eef_px = project_upright(M, eef[None], SIZE, SIZE)[0]
        g = bx[scene.allnames.index(GRIPPER)][1]
        rec["cams"][key] = {"image": f"{stem}.png", "label": f"{stem}_label.npy", "camera": cam, "world_to_pixel_raw": np.asarray(M).round(6).tolist(),
                            "entities": ents, "eef_px": eef_px.round(2).tolist(), "eef_1000": point_to_1000(eef_px, SIZE, SIZE),
                            "eef_in_gripper_box": (bool(g is not None and g[0] - 8 <= eef_px[0] <= g[2] + 8 and g[1] - 8 <= eef_px[1] <= g[3] + 8) if key == "agentview" else None)}
    rec.update({"label_names": scene.allnames, "poses": scene.poses(), "contacts": contacts, "predicates": scene.predicates(),
                "goal": scene.goal, "goal_truth": scene.goal_truth(), "success": scene.success(), "eef_pos": eef.round(5).tolist(),
                "gripper_qpos": np.asarray(d.qpos[scene.env.robots[0]._ref_gripper_joint_pos_indexes]).round(5).tolist(), "held": held})
    np.save(out_dir / f"f{t:04d}_simstate.npy", scene.sim.get_state().flatten())     # re-render handle
    return rec


def fixture_poses_of(env) -> dict:
    """pos / quat of every joint-less, non-robot body of the compiled model (the fixtures and the arena)."""
    m = env.sim.model
    return {m.body_id2name(i): (np.array(m.body_pos[i]), np.array(m.body_quat[i])) for i in range(m.nbody)
            if m.body_jntnum[i] == 0 and m.body_dofnum[i] == 0 and not m.body_id2name(i).startswith(("robot", "gripper", "world", "mount"))}


def pin_fixtures(env, poses: dict) -> dict:
    """Write the episode's fixture poses into the compiled model (the benchmark re-draws them at every reset, usually
    within 1-2 cm, while an initial state only stores the joints). Keys are compiled body names or BDDL fixture names
    (-> '<name>_main'); a key that is not a joint-less, non-robot body of this model is ignored (a recorded model
    description also lists the movable objects), but an episode whose poses match no body at all is an error."""
    m = env.sim.model; ok = fixture_poses_of(env); done = {}
    for k, (pos, quat) in poses.items():
        b = k if k in ok else (k + "_main" if (k + "_main") in ok else None)
        if b is None:
            continue
        i = m.body_name2id(b)
        m.body_pos[i] = np.asarray(pos, float); m.body_quat[i] = np.asarray(quat, float)      # sim-ok (the pin itself)
        done[b] = (np.asarray(pos, float), np.asarray(quat, float))
    if poses and not done:
        raise RuntimeError(f"fixture poses {sorted(poses)[:4]}...: none matches a fixture body of the environment")
    return done


def check_libero() -> None:
    """Import LIBERO's path configuration once (it prompts on the very first import of a fresh install)."""
    try:
        import libero.libero  # noqa: F401
    except ImportError as ex:
        raise SystemExit(f"the render stage needs LIBERO (see the README, Install): {ex}") from None


def make_env(bddl_path):
    from libero.libero.envs import OffScreenRenderEnv
    kw = dict(camera_heights=128, camera_widths=128, horizon=10 ** 7)       # no step limit: an episode may be longer than LIBERO's default 1000
    env = OffScreenRenderEnv(bddl_file_name=str(bddl_path), **kw)           # sim-ok (the one place an env is built)
    env.seed(0)
    return env


def run_episode(env, actions: np.ndarray, init_state: np.ndarray, fixture_poses: dict | None = None, policy=None, settle: int = 0) -> dict:
    """reset -> pin -> init_state -> `settle` zero actions -> the actions until the last one or `done`.
    policy (CapturePolicy) sees the observation before every action; without actions it sees the settled observation once."""
    actions = np.asarray(actions, np.float64)
    env.reset()                                                # sim-ok
    if fixture_poses:
        pin_fixtures(env, fixture_poses)
    drawn = fixture_poses_of(env)
    env.sim.set_state_from_flattened(np.asarray(init_state, np.float64))      # sim-ok
    env.sim.forward()                                          # sim-ok
    zero = np.zeros(env.robots[0].action_dim)
    obs = env.env._get_observations(force_update=True)         # the observation of the initial state itself
    for _ in range(settle):
        obs, _, _, _ = env.step(zero)                          # sim-ok
    ee, done, steps = [], False, 0
    if policy is not None and len(actions) == 0:
        policy.get_action(obs)
    for t in range(len(actions)):
        a = policy.get_action(obs) if policy is not None else actions[t]
        obs, _, done, _ = env.step(a)                          # sim-ok
        ee.append(np.asarray(obs["robot0_eef_pos"], float).copy()); steps = t + 1
        if done:
            break
    return {"done": bool(done), "total_steps": steps, "ee_positions": np.asarray(ee).reshape(-1, 3), "fixture_poses": drawn}


FINAL_REST_STEPS = 30  # final frame: at most this many further steps with the arm still, until released objects have landed


def rest_scene(env, scene: Scene, last_action, closing: bool) -> int:
    """Many demonstrations end the moment the goal predicate turns true, with the object still falling into its container.
    Hold the arm (zero motion, the last gripper command) until every object rests on the scene or is carried."""
    hold = np.zeros(len(last_action)); hold[6] = last_action[6]; n = 0
    while n < FINAL_REST_STEPS:
        c = scene.contacts(); carried = set(scene.carried(c)) if closing else set()
        if all(o in carried or resting({"contacts": c}, o) for o in scene.objects):
            break
        env.step(hold); n += 1                                 # sim-ok
    return n


def save_fixture_poses(path, poses: dict) -> None:
    """npz with '<body>__pos' (3,) and '<body>__quat' (4, wxyz) per fixture body."""
    arrays = {}
    for name, (pos, quat) in poses.items():
        arrays[f"{name}__pos"] = np.asarray(pos, np.float64); arrays[f"{name}__quat"] = np.asarray(quat, np.float64)
    np.savez(path, **arrays)


def capture_episode(ep, out_root: Path, pipeline: str = imaging.DEFAULT, max_dev_mm: float | None = None, require_done: bool = True) -> dict:
    """Replay one EpisodeRecord, capture t0 / first grasp / first place / (mid) / interior / terminal frames, verify the replay."""
    out = Path(out_root) / "frames" / ep.episode_id; out.mkdir(parents=True, exist_ok=True)
    for old in [out / "episode.json", *out.glob("f[0-9]*")]:      # a re-render starts clean: new images never sit next to old labels,
        old.unlink(missing_ok=True)                               # and an interrupted or failed one does not look finished
    env = make_env(ep.bddl_path)
    try:
        scene = Scene(env); frames = []; T0 = len(ep.actions)
        pol = CapturePolicy(ep.actions, scene, None, ep.episode_id)
        closing = lambda t: bool(0 < t <= T0 and ep.actions[t - 1][6] > 0)          # the gripper command that led to step t
        pol.on_capture = lambda kind, t, obs, held: frames.append(snapshot(scene, kind, t, out, ep.episode_id, held, pipeline, closing(t)))
        r1 = run_episode(env, ep.actions, ep.init_state, ep.fixture_poses, pol, ep.settle_steps)
        T = int(r1["total_steps"]); fixtures = r1["fixture_poses"]
        if T0:
            rest_scene(env, scene, ep.actions[T - 1], closing(T))
            frames.append(snapshot(scene, "final", T, out, ep.episode_id, None, pipeline, closing(T)))
        keep = set(interior.choose([t for t in pol.spare_order if t in pol.spare_taken], pol.captured + [T]))
        for f in [f for f in frames if f["kind"] == "interior" and f["frame"] not in keep]:
            frames.remove(f)
            for suf in ("_agentview.png", "_wrist.png", "_agentview_label.npy", "_wrist_label.npy", "_simstate.npy"):
                (out / f"f{f['frame']:04d}{suf}").unlink(missing_ok=True)
        frames.sort(key=lambda f: (f["frame"], f["kind"] == "final"))
        objects, ents, fixt, regions, goal = scene.objects, scene.ents, scene.fixtures, scene.regions, scene.goal
        r2 = run_episode(env, ep.actions, ep.init_state, fixtures, None, ep.settle_steps) if T0 else r1      # plain run on the same fixture poses
    finally:
        env.close()
    ee1, ee2 = np.asarray(r1["ee_positions"]), np.asarray(r2["ee_positions"])
    identical = ee1.shape == ee2.shape and bool(np.array_equal(ee1, ee2))
    dev = float("nan")
    if ep.ref_ee is not None and T0:
        n = min(len(ee2), len(ep.ref_ee))
        dev = float(np.abs(ee2[:n] - ep.ref_ee[:n, :3]).max() * 1000) if n > 0 else float("nan")
    dev_ok = max_dev_mm is None or dev != dev or dev <= max_dev_mm
    ok = (not T0) or ((bool(r2["done"]) or not require_done) and identical and dev_ok)
    check = {"episode_id": ep.episode_id, "suite": ep.suite, "task_id": ep.task_id, "done": bool(r2["done"]), "steps": int(r2["total_steps"]),
             "n_actions": T0, "dev_mm": round(dev, 4), "capture_identical": identical, "fixtures_pinned": bool(ep.fixture_poses), "PASS": bool(ok)}
    # episode record: init_state + fixture poses, actions, per-frame light state (pre-step frames 0..T-1 + terminal)
    eef = np.array(pol.eef[:T] + [frames[-1]["eef_pos"]]); objp = np.array(pol.obj)
    np.savez_compressed(out / "episode.npz", init_state=ep.init_state, actions=ep.actions, eef_pre=eef, obj_pos_pre=objp,
                        gripper_qpos_pre=np.array(pol.grip), ee_post=ee2, objects=np.array(objects),
                        fixture_names=np.array(list(fixtures)), fixture_pos=np.array([v[0] for v in fixtures.values()]),
                        fixture_quat=np.array([v[1] for v in fixtures.values()]))
    save_fixture_poses(out / "fixtures.npz", fixtures)
    meta = {"episode_id": ep.episode_id, "suite": ep.suite, "task_id": ep.task_id, "task_name": ep.task_name, "demo": ep.demo, "instruction": ep.instruction,
            "bddl": str(ep.bddl_path), "source": ep.source, "n_actions": T0, "n_steps": T, "grasp": pol.grasp, "place": pol.place, "mid": pol.mid, "goal": goal,
            "interior": {"spares": pol.spare_order, "rendered": pol.spare_taken, "kept": sorted(keep), "gap": interior.GAP},
            "entities": ents, "objects": objects, "fixtures": fixt, "regions": regions,
            "init_file": "episode.npz", "fixture_file": "fixtures.npz", "settle_steps": ep.settle_steps,
            "replay_check": check, "frames": [f["frame"] for f in frames], "frame_kinds": {str(f["frame"]): f["kind"] for f in frames}, "source_extra": ep.extra}
    for f in frames:
        json.dump(f, open(out / f"f{f['frame']:04d}.json", "w"))
    tmp = out / "episode.json.tmp"       # written last and atomically: its presence marks a finished episode (--resume)
    with open(tmp, "w") as f:
        json.dump(meta, f, indent=1)
    os.replace(tmp, out / "episode.json")
    return meta
