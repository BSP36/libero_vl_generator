"""ground1_alt (written to pool.jsonl only): free phrasing without a box-format hint."""
from ..common.coords import fmt_box
from .base import cand, unique_visible, target

QTYPE, STATUS = "ground1_alt", "pool_only"
PROMPT = "In {frame}, what is the position of the {noun}?"


def candidates(frame, episode, rng):
    return [cand(QTYPE, PROMPT, {"noun": e["noun"]}, f"The {e['noun']} is the object in {fmt_box(e['bbox_1000'])}.", [], [target(e)], key=e["name"])
            for e in unique_visible(frame)]
