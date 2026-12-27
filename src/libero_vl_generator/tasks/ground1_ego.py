"""ground1_ego: single-object grounding in the Left-Wrist View (eye-in-hand, the second image). Coordinates are
0-1000 of the upright 256 px WRIST image (meta.coords_view = 'wrist'). GT: the wrist label map box of a scene-unique noun,
>= MIN_VISIBLE px; movable objects only (kind 'object', no fixtures) whose wrist box touches < 2 image borders
(fixtures filling / clipped in the wrist view give near-full-frame or ambiguous boxes). Never in a one-image format.
Answer styles prompts/answers/ground1_ego.json: pos / neighbour are computed in the wrist image (answers say 'of {view2}')."""
from ..common.coords import fmt_box
from ..common.answer_styles import position_phrase, neighbour
from .base import cand, ents, noun_counts, target, syn, borders, MIN_VISIBLE

QTYPE, STATUS, EGO = "ground1_ego", "main", True
PROMPT = "Where is the {noun} in {view2}? Please provide the bounding box in format (x1, y1, x2, y2)."
ANSWER = "The {noun} is the object in {b}."
MAX_BORDERS = 2            # a wrist box touching this many image borders is not a target


def candidates(frame, episode, rng):
    cnt = noun_counts(frame); out = []; W = ents(frame, "wrist")
    for e in W:
        if not e.get("bbox_px") or e["visible_px"] < MIN_VISIBLE or cnt.get(e["noun"], 0) != 1 or e.get("kind") != "object" or borders(e["bbox_px"]) >= MAX_BORDERS:
            continue
        b = fmt_box(e["bbox_1000"]); n = e["noun"]
        alts = [f"The {n} is located at {b}.", b] + [ANSWER.format(noun=s, b=b) for s in syn(n)]
        out.append(cand(QTYPE, PROMPT, {"noun": n}, ANSWER.format(noun=n, b=b), alts, [target(e, "wrist")], key=e["name"], coords_view="wrist",
                        slots={"b": b, "pos": position_phrase(e["bbox_1000"]), "neighbour": neighbour(frame, e, W, cnt)}))
    return out
