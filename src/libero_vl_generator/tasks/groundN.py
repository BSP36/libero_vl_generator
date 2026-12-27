"""groundN: all instances of a noun that occurs >= 2 times (the list format of the Xiaomi-Robotics-0 report, Fig. 8, boxes sorted by x1).
GT: segmentation boxes of every visible instance; asked only when every instance of the noun in the scene is visible.
Answer slots: list (the canonical '- (..)' lines), boxes ('(..), (..) and (..)', x1 order = left to right), boxes_c
(', '-joined, the short style), n (count word), boxes_pos ('one at (..) on the left side and one at (..) ...', None when a
box has no position phrase); variant 'many' (always >= 2 instances)."""
from ..common.coords import fmt_box
from ..common.lex import plural, MASS_NOUNS, NUMBER_WORDS
from ..common.answer_styles import position_phrase
from ..common.lex import join_list
from .base import cand, visible, noun_counts, target

QTYPE, STATUS = "groundN", "main"
PROMPT = "What are the bounding boxes for the {plural} in {view}?"


def candidates(frame, episode, rng):
    out = []; cnt = noun_counts(frame); vis = visible(frame)
    for n, c in cnt.items():
        inst = sorted([e for e in vis if e["noun"] == n], key=lambda e: (e["bbox_1000"][0], e["bbox_1000"][1]))
        if c < 2 or len(inst) != c:
            continue
        p = f"packs of {n}" if n in MASS_NOUNS else plural(n); bs = [fmt_box(e["bbox_1000"]) for e in inst]
        lst = ",\n".join(f"- {b}" for b in bs); ans = f"The {p} are found in the following regions:\n" + lst + "."
        ps = [position_phrase(e["bbox_1000"]) for e in inst]
        slots = {"list": lst, "boxes": join_list(bs), "boxes_c": ", ".join(bs), "n": NUMBER_WORDS.get(len(bs), str(len(bs))),
                 "boxes_pos": None if None in ps else join_list([f"one at {b} {q}" for b, q in zip(bs, ps)])}
        alts = [f"The {p} are at " + ", ".join(bs[:-1]) + f" and {bs[-1]}."]
        out.append(cand(QTYPE, PROMPT, {"plural": p}, ans, alts, [target(e) for e in inst], key=n, slots=slots, variant="many"))
    return out
