"""yn_left (minor type): image-space left/right of two unique visible entities (centres > 150/1000 apart in x).

answer slots (facts only): b_x / b_y = the two boxes; the 'No' answers say 'to the right of', which the margin
guarantees (facts.left_right agrees by construction)."""
import itertools
from ..common import facts
from .base import cand, unique_visible, yn_alts

QTYPE, STATUS = "yn_left", "minor"
PROMPT = "In {view}, is the {x} to the left of the {y}? Answer yes or no."


def candidates(frame, episode, rng):
    out = []
    for a, b in itertools.permutations(unique_visible(frame), 2):
        ca = (a["bbox_1000"][0] + a["bbox_1000"][2]) / 2; cb = (b["bbox_1000"][0] + b["bbox_1000"][2]) / 2
        if abs(ca - cb) <= 150:
            continue
        yes = ca < cb
        assert facts.left_right(frame, a["name"], b["name"]) == ("left" if yes else "right")
        s = {k: v for k, v in {"b_x": facts.box_of(frame, a["name"]), "b_y": facts.box_of(frame, b["name"])}.items() if v}
        out.append(cand(QTYPE, PROMPT, {"x": a["noun"], "y": b["noun"]}, "Yes." if yes else "No.",
                             yn_alts(yes), answer_yn="yes" if yes else "no", key="yes" if yes else "no", slots=s,
                             variant="yes" if yes else "no"))
    return out
