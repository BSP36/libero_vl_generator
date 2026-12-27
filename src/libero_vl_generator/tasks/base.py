"""Shared pieces of the question types: the Candidate record, entity selection on a frame, view phrases."""
from __future__ import annotations

from dataclasses import dataclass, field

from ..common.lex import noun
from ..common.prompts import fill

MIN_VISIBLE = 100

# A question names the image it is about through the placeholders {view} / {frame} / {view2}; the active output profile
# (common/profile.py) says what each prompt format puts there. Coordinates refer to the base view (the first image)
# except for the wrist-view types (coordinates of the second image; never written in a one-image format).
from ..common.profile import VIEW  # noqa: E402,F401  (filled in place by profile.use)

# Noun paraphrases for answers_alt (conversations keep the canonical LEX noun).
SYNONYMS = {
    "black bowl": ["bowl", "akita black bowl"], "white bowl": ["bowl"], "cream cheese box": ["cream cheese"], "wooden cabinet": ["cabinet", "drawer"],
    "white cabinet": ["cabinet"], "yellow and white mug": ["white and yellow mug", "mug"], "white mug": ["mug"], "red mug": ["mug"],
    "alphabet soup": ["alphabet soup can"], "tomato sauce": ["tomato sauce can"], "cookie box": ["cookies box", "box of cookies"],
    "moka pot": ["coffee pot"], "wooden tray": ["tray"], "desk caddy": ["caddy"], "wooden shelf": ["shelf", "cabinet shelf"], "stove": ["cooktop"],
    "frying pan": ["pan"], "wine rack": ["rack"],
}


@dataclass
class Candidate:
    qtype: str
    question: str                  # canonical wording, content filled, {view} / {frame} / {view2} still open
    answer: str                    # canonical answer (goes into conversations)
    answers_alt: list = field(default_factory=list)
    targets: list = field(default_factory=list)      # [{entity, noun, bbox_px, bbox_1000, visible_px}]
    predicate: dict | None = None
    answer_yn: str | None = None
    key: str = ""                  # what the question is about (dedupe / balance)
    subtype: str | None = None     # task_progress: 'task' | 'atom'; relation: 'support' | 'ground'
    template: str | None = None    # canonical template (all placeholders open); the writer draws a pool wording instead
    values: dict = field(default_factory=dict)       # content placeholder values (noun, x, y, prep, instr, region, state, plural)
    sub: str | None = None         # prompt sub-pool (task_progress: task / atom_put / atom_state)
    coords_view: str = "agentview" # view the answer refers to: agentview | wrist (ground1_ego, yn_exist_ego) | both (both_views)
    slots: dict = field(default_factory=dict)        # answer placeholder values beyond `values` (b, b_y, support, held, scene, pos, ...)
    variant: str | None = None     # answer sub-pool key (yes | no; relation support | ground; both_views none | one | list; ...)


def cand(qtype: str, template: str, values: dict, answer: str, answers_alt=None, targets=None, sub=None, **kw) -> Candidate:
    """Candidate with its canonical wording filled from `values` (view placeholders stay open)."""
    return Candidate(qtype, fill(template, values), answer, list(answers_alt or []), list(targets or []), template=template,
                     values=dict(values), sub=sub, **kw)


def cam(frame: dict, key: str = "agentview") -> dict:
    return frame["cams"][key]


def ents(frame: dict, key: str = "agentview") -> list[dict]:
    return [e for e in cam(frame, key)["entities"] if not e["name"].startswith("__")]


def visible(frame: dict, key: str = "agentview") -> list[dict]:
    """Entities usable as box targets: >= MIN_VISIBLE px, objects not touching the top border (docs/data_format.md)."""
    return [e for e in ents(frame, key) if e["bbox_px"] and e["visible_px"] >= MIN_VISIBLE
            and not (e["kind"] == "object" and e["bbox_px"][1] == 0)]


def noun_counts(frame: dict) -> dict:
    c = {}
    for e in ents(frame):
        c[e["noun"]] = c.get(e["noun"], 0) + 1
    return c


def unique_visible(frame: dict) -> list[dict]:
    cnt = noun_counts(frame)
    return [e for e in visible(frame) if cnt[e["noun"]] == 1]


def target(e: dict, view: str = "agentview") -> dict:
    return {"entity": e["name"], "noun": e.get("noun", e["name"].strip("_")), "bbox_px": e["bbox_px"], "bbox_1000": e["bbox_1000"],
            "visible_px": e["visible_px"], "robot_px_in_box": e.get("robot_px_in_box", 0), "view": view}


def borders(box: list[int], size: int = 256) -> int:
    """Number of image borders a px box touches."""
    x1, y1, x2, y2 = box
    return int(x1 == 0) + int(y1 == 0) + int(x2 == size) + int(y2 == size)


def syn(n: str) -> list[str]:
    return SYNONYMS.get(n, [])


def yn_alts(yes: bool) -> list[str]:
    return ["Yes", "yes"] if yes else ["No", "no"]


def by_name(frame: dict) -> dict:
    return {e["name"]: e for e in ents(frame)}


def noun_of(name: str) -> str:
    return noun(name)


def support(y: str, names: list[str]) -> tuple[str | None, str]:
    """Second argument of On / In -> (owning entity, English phrase): an entity is itself; a region is owned by the
    longest entity prefix ('flat_stove_1_cook_region' -> ('flat_stove_1', 'stove'))."""
    from ..common.predicates import owner, region_phrase
    if y in names:
        return y, noun(y)
    return owner(y, names), (region_phrase(y, names) or y.replace("_", " "))


def ground_surface(frame: dict) -> str:
    """'floor' in the libero_object floor arena, else 'table'."""
    return "floor" if any("__floor__" in v for v in frame["contacts"].values()) else "table"


SURFACE_SUFFIXES = ("_top_side", "_cook_region", "_top_region")    # regions one is ON (cabinet top, stove burner, rack / shelf top)


def preposition(pred: str, arg: str, names: list[str]) -> str:
    """'on' / 'in' for a true On / In(x, arg): In(x, cabinet_1_top_side) is 'on the top of the cabinet', but a cabinet
    drawer region ('wooden_cabinet_1_top_region') is 'in'."""
    if arg in names:
        return "on" if pred == "On" else "in"
    phrase = support(arg, names)[1]
    if "drawer" in phrase or "compartment" in phrase or arg.endswith("_contain_region") or arg.endswith("_heating_region"):
        return "in"
    if " layer of the " in phrase:                    # shelf boards (wooden_two_layer_shelf top / bottom region): 'on the bottom layer'
        return "on"
    if arg.endswith(SURFACE_SUFFIXES):
        return "on"
    return "on" if pred == "On" else "in"


def best_support(frame: dict, x: str, names: list[str]):
    """The one support statement used for x (relation answer, caption sentence): containers ('in the basket', 'in the top
    drawer') before entity supports ('on the plate') before surface regions. -> (prep, owner entity, phrase, atom) or None.
    Decided per spoken phrase group (facts.phrase_truths_of): In and On are both evaluated for every
    region and disagree in ~10 % of the groups; the predicates named like the spoken preposition decide, and an object with
    an ambiguous group (its own predicates all False while the other name is True) gets no support statement."""
    from ..common.facts import phrase_truths_of, resting
    if not resting(frame, x):                   # carried or still falling: a predicate that is true by position alone says nothing yet
        return None
    mine = {k: v for k, v in phrase_truths_of(frame, names).items() if k[0] == x}
    if not mine or any(v["value"] is None for v in mine.values()):
        return None
    true = [(k, v) for k, v in mine.items() if v["value"]]
    if not true:
        return None
    def rank(kv):
        (_, prep, _), v = kv
        return 0 if prep == "in" else 1 if v["args"][1] in names else 2
    (_, prep, ph), v = min(true, key=rank)
    return prep, v["owner"], ph, {"pred": v["pred"], "args": v["args"], "value": True}
