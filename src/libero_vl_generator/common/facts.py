"""Fact slots for grounded yes/no answers.

Every function reads only the frame record (contacts, predicates, held, goal / goal_truth, success, per-camera entities
with boxes) and the episode (entities, objects, instruction, bddl path) and returns None (or an empty list) whenever the
fact is not certain. A template that needs a missing fact is not eligible (answer_styles.choose `available`), so a missing
fact silently falls back to a fact-free style. Never guesses; never touches the simulator; no randomness.

Rules that keep the facts true in the edge cases:
- the support of an object = held (frame `held` AND a gripper contact) > the BDDL support predicate (base.best_support, which
  since best_support uses the same phrase-group rule, phrase_truths_of:
  containers, entity supports, surface regions) > the ground surface ONLY when the contact list is exactly [table] / [floor]
  (an object touching the table and a plate is not "on the table"); anything else (touching only the gripper, leaning on
  another object without a true predicate, no contacts) -> None.
- supports / goal atoms that name a noun occurring twice in the scene, or a table goal region, are not phrased (None).
- left / right only when the box centres differ by > LR_MARGIN (0-1000 units).
- visibility = >= MIN_VISIBLE label pixels; lists are only given when every listed noun is unambiguous at that count.
- scene kind only when the BDDL problem name, the table fixture and the scene token of the task / file name do not
  disagree and at least one of them names a kitchen / living room / study (LIBERO main_table / floor scenes -> None).
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

from .coords import fmt_box
from .lex import noun, counted
from .predicates import is_table_region, owner, target_phrase

MIN_VISIBLE = 100            # = tasks/base.MIN_VISIBLE (kept here to avoid an import cycle)
LR_MARGIN = 150              # yn_left's margin: box centres closer than this are not called left / right
MAX_LIST = 6                 # longer visible-object lists are not spoken
PASSIVE = {"open": "opened", "close": "closed", "turnon": "turned on", "turnoff": "turned off"}
STATE_ADJ = {"open": "open", "close": "closed", "turnon": "turned on", "turnoff": "turned off"}
GRIPPER = "robot gripper"


# ---------------------------------------------------------------- entities / views
def _ents(frame: dict, cam: str = "agentview") -> list[dict]:
    return [e for e in frame["cams"][cam]["entities"] if not e["name"].startswith("__")]


def _scene_noun_counts(frame: dict) -> dict:
    c: dict = {}
    for e in _ents(frame):
        c[e["noun"]] = c.get(e["noun"], 0) + 1
    return c


def _is_unique(frame: dict, name: str) -> bool:
    return _scene_noun_counts(frame).get(noun(name), 0) == 1


def entity(frame: dict, name: str, cam: str = "agentview") -> dict | None:
    for e in frame["cams"][cam]["entities"]:
        if e["name"] == name:
            return e
    return None


def box_of(frame: dict, name: str, cam: str = "agentview") -> str | None:
    """'(x1, y1, x2, y2)' of a scene-unique entity visible (>= MIN_VISIBLE px) in `cam`; None otherwise."""
    e = entity(frame, name, cam)
    if not e or not e.get("bbox_1000") or e.get("visible_px", 0) < MIN_VISIBLE:
        return None
    if not name.startswith("__") and not _is_unique(frame, name):
        return None
    return fmt_box(e["bbox_1000"])


def is_visible(frame: dict, name: str, cam: str = "agentview") -> bool:
    e = entity(frame, name, cam)
    return bool(e and e.get("bbox_px") and e.get("visible_px", 0) >= MIN_VISIBLE)


def visible_nouns(frame: dict, cam: str = "agentview") -> list[str]:
    """Phrases (with article) of the entities with >= MIN_VISIBLE px in `cam`, left -> right by box centre, each noun once:
    'the plate' (one in the scene), 'the two black bowls' (every instance visible), 'a black bowl' / 'two black bowls'
    (some instances of a repeated noun visible: 'the black bowl' would not say which)."""
    vis = [e for e in _ents(frame, cam) if e.get("bbox_1000") and e.get("visible_px", 0) >= MIN_VISIBLE]
    vis.sort(key=lambda e: (e["bbox_1000"][0] + e["bbox_1000"][2]) / 2)
    scene = _scene_noun_counts(frame); out, seen = [], set()
    for e in vis:
        n = e["noun"]
        if n in seen:
            continue
        seen.add(n)
        k = sum(v["noun"] == n for v in vis); m = max(scene.get(n, 0), k)
        out.append(f"the {n}" if m == 1 else f"the {counted(n, k)}" if k == m else counted(n, k))
    return out


def join_and(items: list[str]) -> str | None:
    if not items:
        return None
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def visible_list(frame: dict, cam: str = "agentview", exclude: str | None = None) -> str | None:
    """'the plate, the cookie box and two black bowls' (the visible nouns of `cam`); None when empty or > MAX_LIST.
    Phrased as 'I can see ...' in templates (not a claim that nothing else is there)."""
    vs = [n for n in visible_nouns(frame, cam) if n != f"the {exclude}"]
    return join_and(vs) if 0 < len(vs) <= MAX_LIST else None


def visible_count(frame: dict, n: str, cam: str = "agentview") -> int | None:
    """Number of visible instances of noun n when EVERY instance of the scene is visible (>= MIN_VISIBLE px); else None."""
    inst = [e for e in _ents(frame, cam) if e["noun"] == n]
    scene = _scene_noun_counts(frame).get(n, 0) if cam == "agentview" else len(inst)
    if not inst or len(inst) != scene or any(e.get("visible_px", 0) < MIN_VISIBLE for e in inst):
        return None
    return len(inst)


# ---------------------------------------------------------------- support / container
def held_object(frame: dict) -> str | None:
    """The carried object: frame `held` confirmed by a gripper contact."""
    h = frame.get("held")
    return h if h and "__gripper__" in frame.get("contacts", {}).get(h, []) else None


ROBOT_PARTS = ("__gripper__", "__robot__")


def resting(frame: dict, x: str) -> bool:
    """x is supported by the scene: it touches a fixture or the ground surface, directly or through other objects.
    False for an object that is carried, falling, or lifted together with a carried one."""
    con = frame.get("contacts", {}); seen = set(); todo = [x]
    while todo:
        a = todo.pop()
        if a in seen:
            continue
        seen.add(a)
        for b in con.get(a, []):
            if b in ROBOT_PARTS:
                continue
            if b not in con:                 # not a movable object: a fixture, the table or the floor
                return True
            todo.append(b)
    return False


def _prep(pred: str, arg: str, names: list[str]) -> str:
    from ..tasks.base import preposition
    return preposition(pred, arg, names)


def phrase_truths(frame: dict, episode: dict) -> dict:
    """{(x, prep, phrase): {"value": bool | None, "owner": entity, "args": [x, y] of the deciding predicate}} for every
    On / In predicate of the frame, grouped by how it is SAID ('on the stove' = On(x, flat_stove_1) and
    On(x, flat_stove_1_cook_region); 'in the basket' = In / On(x, basket_1_contain_region)). The renderer evaluates both
    In and On for every region and they disagree in ~10 % of the groups (In(contain) True / On(contain) False, On(cook)
    True / On(stove) False, In(top_side) True / On(top_side) False, In(heating) False / On(heating) True). Rule: the
    predicates whose name matches the spoken preposition decide (any True -> True, all False -> False); when they are all
    False but a predicate of the other name is True the group is ambiguous (value None); a group with no matching
    predicate takes the others only when they agree."""
    return phrase_truths_of(frame, episode["entities"])


def phrase_truths_of(frame: dict, names: list[str]) -> dict:
    """phrase_truths for an entity-name list (also used by tasks/base.best_support); each group
    also carries `pred` = the name ('On' / 'In') of the deciding predicate."""
    from ..tasks.base import support, preposition
    groups: dict = {}
    for p in frame.get("predicates", []):
        if p.get("value") is None or len(p.get("args", [])) != 2:
            continue
        x, y = p["args"]; o, ph = support(y, names); prep = preposition(p["pred"], y, names)
        g = groups.setdefault((x, prep, ph), {"preds": []})
        g["preds"].append((p["pred"].lower(), bool(p["value"]), [x, y], p["pred"], o))
    out = {}
    for k, g in groups.items():       # a group may merge same-noun entities (plate_1 / plate_2): the owner is the deciding one's
        match = [q[1:] for q in g["preds"] if q[0] == k[1]]
        other = [q[1:] for q in g["preds"] if q[0] != k[1]]
        if match and any(v for v, *_ in match):
            val, (args, pred, owner) = True, next(rest for v, *rest in match if v)
        elif match and not any(v for v, *_ in other):
            val, (args, pred, owner) = False, match[0][1:]
        elif not match and len({v for v, *_ in other}) == 1:
            val, (args, pred, owner) = other[0][0], other[0][1:]
        else:
            val, (args, pred, owner) = None, g["preds"][0][2:]
        out[k] = {"value": val, "owner": owner, "args": args, "pred": pred}
    return out


def support_of(frame: dict, episode: dict, x: str) -> tuple[str, str, str | None] | None:
    """Where object x is -> (prep, phrase with article, box text of the support or None), e.g. ('in', 'the robot
    gripper', '(..)'), ('in', 'the top drawer of the wooden cabinet', '(..)'), ('on', 'the table', None). None = unknown.
    Order: held > containers ('in') > entity supports > surface regions (as base.best_support) over the phrase groups
    whose value is True (phrase_truths); an ambiguous group of x makes the support unknown."""
    names = episode["entities"]
    if held_object(frame) == x:
        return "in", f"the {GRIPPER}", box_of(frame, "__gripper__")
    if frame.get("held") == x:
        return None
    mine = {k: v for k, v in phrase_truths(frame, episode).items() if k[0] == x}
    if any(v["value"] is None for v in mine.values()):
        return None
    true = [(k, v) for k, v in mine.items() if v["value"]]
    if true:
        def rank(kv):
            (_, prep, _), v = kv
            return (0 if prep == "in" else 1 if v["args"][1] in names else 2)
        (_, prep, ph), v = min(true, key=rank); o = v["owner"]
        if o is None or not _is_unique(frame, o) or not ph or "_" in ph:
            return None
        return prep, f"the {ph}", box_of(frame, o)
    c = frame.get("contacts", {}).get(x)
    if c in (["__table__"], ["__floor__"]):
        return "on", "the " + c[0].strip("_"), None
    return None


def where(frame: dict, episode: dict, x: str) -> str | None:
    """'in the top drawer of the wooden cabinet' / 'on the table' / 'in the robot gripper'; None = unknown."""
    s = support_of(frame, episode, x)
    return f"{s[0]} {s[1]}" if s else None


def where_unless(frame: dict, episode: dict, x: str, prep: str, y_phrase: str) -> str | None:
    """where(x), unless it reads like the asked relation 'prep the y_phrase' (same preposition and the same phrase, or
    a part of the same thing: 'on the stove' vs 'on the stove' from the cook region, 'on the top of the wooden cabinet'
    vs 'on the wooden cabinet'); then None (a 'No' answer must never seem to contradict itself)."""
    s = support_of(frame, episode, x)
    if not s:
        return None
    p, ph, _ = s
    ph = ph[4:] if ph.startswith("the ") else ph
    if p == prep and (ph == y_phrase or ph.endswith(" " + y_phrase) or y_phrase.endswith(" " + ph)):
        return None
    if ph == y_phrase:
        return None
    return f"{p} the {ph}"


# ---------------------------------------------------------------- goal atoms
def atom_parts(atom: list[str], frame: dict, episode: dict) -> dict | None:
    """BDDL goal atom -> {kind: put|state, x, prep, y | region, op}; None when ambiguous (a noun twice in the scene,
    an owner of a region twice) or unphrasable (table goal regions, unknown predicates)."""
    names = episode["entities"]; cnt = _scene_noun_counts(frame); p = atom[0].lower(); args = atom[1:]
    def ok(arg):
        o = arg if arg in names else owner(arg, names)
        return o is not None and cnt.get(noun(o), 0) == 1
    if p in ("on", "in") and len(args) == 2:
        x, y = args
        if x not in names or not ok(x) or not ok(y) or (y not in names and is_table_region(y)):
            return None
        ph = target_phrase(y, names)
        if "_" in ph:
            return None
        return {"kind": "put", "x": noun(x), "obj": x, "prep": _prep(p.capitalize(), y, names), "y": ph}
    if p in PASSIVE and len(args) == 1 and ok(args[0]) and not is_table_region(args[0]):
        ph = target_phrase(args[0], names)
        if "_" in ph:
            return None
        return {"kind": "state", "region": ph, "op": p}
    return None


def done_phrase(a: dict) -> str:
    """'the black bowl is on the plate' / 'the top drawer of the wooden cabinet is open'."""
    if a["kind"] == "put":
        return f"the {a['x']} is {a['prep']} the {a['y']}"
    return f"the {a['region']} is {STATE_ADJ[a['op']]}"


def todo_phrase(a: dict) -> str:
    """'the black bowl still has to be put on the plate' / 'the stove still has to be turned on'."""
    if a["kind"] == "put":
        return f"the {a['x']} still has to be put {a['prep']} the {a['y']}"
    return f"the {a['region']} still has to be {PASSIVE[a['op']]}"


def _atoms(frame: dict, episode: dict, want: bool, skip: int | None = None) -> list[str] | None:
    """Phrases of the goal atoms whose truth == want (excluding index `skip`); None when any goal atom is unknown or
    unphrasable (a partial list could hide the atom that matters)."""
    goal, truth = frame.get("goal") or [], frame.get("goal_truth") or []
    if not goal or len(goal) != len(truth) or any(v is None for v in truth):
        return None
    parts = [atom_parts(a, frame, episode) for a in goal]
    if any(p is None for p in parts):
        return None
    return [(done_phrase if want else todo_phrase)(p) for i, (p, v) in enumerate(zip(parts, truth)) if bool(v) == want and i != skip]


def done_atoms(frame: dict, episode: dict, skip: int | None = None) -> list[str] | None:
    return _atoms(frame, episode, True, skip)


def unmet_atoms(frame: dict, episode: dict, skip: int | None = None) -> list[str] | None:
    return _atoms(frame, episode, False, skip)


# ---------------------------------------------------------------- left / right
def left_right(frame: dict, x: str, y: str, cam: str = "agentview", margin: float = LR_MARGIN) -> str | None:
    """'left' if x's box centre is left of y's by > margin, 'right' if right by > margin, else None."""
    a, b = entity(frame, x, cam), entity(frame, y, cam)
    if not a or not b or not a.get("bbox_1000") or not b.get("bbox_1000"):
        return None
    ca = (a["bbox_1000"][0] + a["bbox_1000"][2]) / 2; cb = (b["bbox_1000"][0] + b["bbox_1000"][2]) / 2
    if abs(ca - cb) <= margin:
        return None
    return "left" if ca < cb else "right"


# ---------------------------------------------------------------- scene kind
KINDS = {"kitchen": "kitchen", "living_room": "living room", "study": "study"}
_PROBLEM = re.compile(r"\(problem\s+LIBERO_(Kitchen|Living_Room|Study)_Tabletop_Manipulation\)", re.I)
_TABLE = re.compile(r"\b(kitchen|living_room|study)_table\s+-\s+\w+")
_NAME = [(re.compile(r"(^|[_/])KITCHEN_SCENE\d+"), "kitchen"), (re.compile(r"(^|[_/])LIVING_ROOM_SCENE\d+"), "living room"),
         (re.compile(r"(^|[_/])STUDY_SCENE\d+"), "study")]


@lru_cache(maxsize=4096)
def _bddl_kind(path: str) -> tuple:
    """(problem kind, table kind) of a BDDL file; (None, None) if unreadable. Cached per path."""
    try:
        t = Path(path).read_text()
    except OSError:
        return (None, None)
    m = _PROBLEM.search(t); tb = _TABLE.search(t)
    return (KINDS[m.group(1).lower()] if m else None, KINDS[tb.group(1)] if tb else None)


def scene_kind(episode: dict) -> str | None:
    """'kitchen' | 'living room' | 'study' from the episode's BDDL (problem name, table fixture) and the scene token of
    its task / file name (KITCHEN_SCENE3_...); None when unsure or they disagree."""
    path = episode.get("bddl") or episode.get("bddl_path") or ""
    votes = list(_bddl_kind(str(path))) if path else [None, None]
    for name in (episode.get("task_name") or "", Path(str(path)).name):
        votes.append(next((k for rx, k in _NAME if rx.search(name)), None))
    ks = {v for v in votes if v}
    return ks.pop() if len(ks) == 1 else None
