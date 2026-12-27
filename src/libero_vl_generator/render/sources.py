"""Input contract (docs/data_format.md): an episode = a BDDL file + an initial simulator state (+ optionally the actions of a
demonstration, the fixture poses of its scene and a reference end-effector path).

The input of a build is an EPISODE LIST (jsonl, one entry per line, '#' comments allowed), written by hand or by
`scripts/make_episode_list.py`. Three kinds of entry, told apart by their keys:

  {"bddl": "<task>.bddl", "npz": "<episode>.npz"}
      npz keys: init_state (flattened MuJoCo state, required); actions (T, 7) (alias: action; optional);
      fixture_names / fixture_pos / fixture_quat (optional, the fixture poses of the scene);
      ee_pos (T, 3) end-effector position AFTER action t, or state (T, >= 3) whose first 3 columns are the
      end-effector position BEFORE action t (both optional; used by the replay check only).
  {"bddl": "<task>.bddl", "hdf5": "<task>_demo.hdf5", "demo": "demo_0"}
      a demonstration of the public LIBERO datasets: init_state = states[0], actions = actions, reference = obs/ee_pos,
      fixture poses = the top-level bodies of the demo's recorded model description (read as TEXT, never compiled).
  {"bddl": "<task>.bddl", "init_file": "<task>.pruned_init", "index": 3}
      BDDL + initial state only (a row of a LIBERO init file, or of an .npy array): no actions, so only the first
      frame is captured.

Optional keys of every entry: settle_steps (zero actions run after the initial state is set and before frame 0; default
0 for an episode with actions, whose first action belongs to the initial state, and 10 for an initial state alone, the
usual wait of LIBERO evaluations while the objects come to rest), episode_id (default: built from suite / task / demo), suite (default: the BDDL's directory
name), task_id, instruction (must equal the BDDL :language), meta (free-form dict, copied to every sample of the episode).
Relative paths are resolved against the directory of the list file. No simulator import here."""
from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class EpisodeRecord:
    episode_id: str
    suite: str
    task_id: str
    task_name: str
    demo: str
    instruction: str
    bddl_path: Path
    init_state: np.ndarray
    actions: np.ndarray                         # (T, 7) float32; T = 0 for a BDDL + initial-state entry
    fixture_poses: dict | None = None           # {body or fixture name: (pos (3,), quat wxyz (4,))}; None = not pinned
    ref_ee: np.ndarray | None = None            # (n, 3) end-effector position AFTER action t of the source (replay check)
    settle_steps: int = 0                       # zero actions between the initial state and frame 0
    source: str = "npz"                         # npz | hdf5 | init
    extra: dict = field(default_factory=dict)


def bddl_language(path: Path) -> str:
    m = re.search(r"\(:language\s+([^()]+?)\s*\)", Path(path).read_text())
    if not m or not m.group(1).strip() or "{" in m.group(1) or "}" in m.group(1):
        raise ValueError(f"{path}: no usable (:language ...) line (it must be non-empty, without parentheses or braces)")
    return m.group(1).strip()


def _same_text(a: str, b: str) -> bool:
    return a.strip().rstrip(".").lower() == b.strip().rstrip(".").lower()


def episode_id(entry: dict) -> str:
    """The entry's own 'episode_id', else '<suite>__<task>__<demo>' ('/' is never part of an id: it names a directory)."""
    if entry.get("episode_id"):
        return str(entry["episode_id"])
    bddl = Path(entry["bddl"])
    return f"{entry.get('suite') or bddl.parent.name}__{bddl.stem}__{_demo(entry)}"


def _demo(entry: dict) -> str:
    if entry.get("hdf5"):
        return str(entry.get("demo", "demo_0"))
    if entry.get("init_file"):
        return f"init{int(entry.get('index', 0)):03d}"
    return str(entry.get("demo") or Path(entry["npz"]).stem)


def model_fixture_poses(model_xml: str) -> dict:
    """{body name: (pos, quat wxyz)} of the top-level bodies of a recorded MuJoCo model description. The text is only
    parsed: nothing is compiled or loaded from it. The replay pins the entries that are joint-less bodies (fixtures) of the
    freshly built environment and ignores the others."""
    wb = ET.fromstring(model_xml).find("worldbody")
    out = {}
    for b in (wb.findall("body") if wb is not None else []):
        if b.get("name"):
            out[b.get("name")] = (np.array((b.get("pos") or "0 0 0").split(), float), np.array((b.get("quat") or "1 0 0 0").split(), float))
    return out


def _load_npz(entry: dict) -> dict:
    z = np.load(entry["npz"], allow_pickle=False)
    if "init_state" not in z.files:
        raise KeyError(f"{entry['npz']}: no init_state")
    key = "actions" if "actions" in z.files else ("action" if "action" in z.files else None)
    acts = np.asarray(z[key], np.float32) if key else np.zeros((0, 7), np.float32)
    fx = None
    if "fixture_names" in z.files:
        fx = {str(n): (np.asarray(p, float), np.asarray(q, float)) for n, p, q in zip(z["fixture_names"], z["fixture_pos"], z["fixture_quat"])}
    ref = None
    if "ee_pos" in z.files:
        ref = np.asarray(z["ee_pos"], np.float64)[:, :3]
    elif "state" in z.files and len(acts):
        s = np.asarray(z["state"], np.float64)
        if len(s) != len(acts):
            raise ValueError(f"{entry['npz']}: state {len(s)} != actions {len(acts)}")
        ref = s[1:, :3]                         # the position before action t + 1 = after action t
    return dict(init_state=np.asarray(z["init_state"], np.float64), actions=acts, fixture_poses=fx, ref_ee=ref, source="npz")


def _load_hdf5(entry: dict) -> dict:
    import h5py
    with h5py.File(entry["hdf5"], "r") as f:
        d = f["data"][entry.get("demo", "demo_0")]
        init = np.asarray(d["states"][0], np.float64)
        acts = np.asarray(d["actions"], np.float32)
        ref = np.asarray(d["obs"]["ee_pos"], np.float64) if "obs" in d and "ee_pos" in d["obs"] else None
        xml = d.attrs.get("model_file") if entry.get("pin_fixtures", True) else None    # sim-ok (parsed as text, never compiled)
    return dict(init_state=init, actions=acts, fixture_poses=(model_fixture_poses(xml) if xml else None), ref_ee=ref, source="hdf5")


def _load_init(entry: dict) -> dict:
    p = Path(entry["init_file"])
    if p.suffix == ".npy":
        states = np.load(p)
    else:                                      # LIBERO init files (.init / .pruned_init) are torch pickles of a (n, d) array
        import torch
        states = np.asarray(torch.load(p, weights_only=False))
    states = np.atleast_2d(np.asarray(states, np.float64)); i = int(entry.get("index", 0))
    if i >= len(states):
        raise IndexError(f"{p}: index {i} >= {len(states)} states")
    return dict(init_state=states[i], actions=np.zeros((0, 7), np.float32), fixture_poses=None, ref_ee=None, source="init")


def load_episode(entry: dict) -> EpisodeRecord:
    """One episode-list entry -> EpisodeRecord."""
    bddl = Path(entry["bddl"])
    if not bddl.exists():
        raise FileNotFoundError(f"BDDL file {bddl}")
    d = _load_hdf5(entry) if entry.get("hdf5") else _load_init(entry) if entry.get("init_file") else _load_npz(entry)
    lang = bddl_language(bddl)
    if entry.get("instruction") and not _same_text(entry["instruction"], lang):
        raise ValueError(f"{bddl.name}: list instruction {entry['instruction']!r} != BDDL :language {lang!r}")
    if d["actions"].ndim != 2 or d["actions"].shape[1] != 7:
        raise ValueError(f"{episode_id(entry)}: actions {d['actions'].shape}, expected (T, 7)")
    suite = entry.get("suite") or bddl.parent.name
    return EpisodeRecord(episode_id=episode_id(entry), suite=suite, task_id=str(entry["task_id"] if entry.get("task_id") is not None else f"{suite}/{bddl.stem}"),
                         task_name=bddl.stem, demo=_demo(entry), instruction=lang, bddl_path=bddl, init_state=d["init_state"],
                         actions=d["actions"], fixture_poses=d["fixture_poses"], ref_ee=d["ref_ee"], source=d["source"],
                         settle_steps=int(entry.get("settle_steps", 0 if len(d["actions"]) else 10)),
                         extra={"meta": entry.get("meta") or {}, "n_frames": int(len(d["actions"])),
                                **{k: str(entry[k]) for k in ("npz", "hdf5", "init_file") if entry.get(k)},
                                **({"index": int(entry.get("index", 0))} if entry.get("init_file") else {})})


def read_episode_list(path) -> list[dict]:
    """Entries of a list file, relative paths resolved against its directory; duplicated episode ids are an error."""
    base = Path(path).resolve().parent; out = []
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        e = json.loads(line)
        for k in ("bddl", "npz", "hdf5", "init_file"):
            if e.get(k) and not Path(e[k]).is_absolute():
                e[k] = str(base / e[k])
        out.append(e)
    ids = [episode_id(e) for e in out]
    if len(set(ids)) != len(ids):
        dup = sorted({i for i in ids if ids.count(i) > 1})
        raise ValueError(f"{path}: duplicated episode ids {dup[:5]}")
    bad = [i for i in ids if "/" in i or len(i) > 200]
    if bad:
        raise ValueError(f"{path}: episode ids must be directory names of at most 200 characters: {bad[:3]}")
    return out
