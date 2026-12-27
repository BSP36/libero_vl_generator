"""ground1: single-object grounding. Prompt and answer follow the grounding format of the Xiaomi-Robotics VLMs.
GT: visible-pixel box of the entity from the segmentation (unique noun only). Wording pool prompts/ground1.json; answer
styles prompts/answers/ground1.json (slots b, pos = 3x3 grid phrase or None, neighbour = nearby unique noun or None)."""
from ..common.coords import fmt_box
from ..common.answer_styles import position_phrase, neighbour
from .base import cand, unique_visible, target, syn, ents, noun_counts

QTYPE, STATUS = "ground1", "main"
PROMPT = "Where is the {noun} in {view}? Please provide the bounding box in format (x1, y1, x2, y2)."
ANSWER = "The {noun} is the object in {b}."


def candidates(frame, episode, rng):
    out = []; E = ents(frame); cnt = noun_counts(frame)
    for e in unique_visible(frame):
        b = fmt_box(e["bbox_1000"]); n = e["noun"]
        alts = [f"The {n} is located at {b}.", b] + [ANSWER.format(noun=s, b=b) for s in syn(n)]
        out.append(cand(QTYPE, PROMPT, {"noun": n}, ANSWER.format(noun=n, b=b), alts, [target(e)], key=e["name"],
                        slots={"b": b, "pos": position_phrase(e["bbox_1000"]), "neighbour": neighbour(frame, e, E, cnt)}))
    return out
