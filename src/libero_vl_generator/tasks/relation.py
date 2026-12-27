"""relation: "on which thing can I find X" (Xiaomi-Robotics-0 report, Fig. 8, Embodied Grounding with Reasoning).
GT: the BDDL predicates of the frame (On(x, entity) first, then In(x, region of an entity)) -> support entity and its
box; 'On the table.' only when x touches nothing but the table (contact list), so a support the predicate missed
never becomes 'table'. Held objects and objects with an ambiguous / unseen support are skipped.
Answer slots: variant 'support' -> prep, support (phrase), b_y (support box), b (the object's box), pos_y (support
position phrase or None); variant 'region' (the support is a part of an entity: a drawer, a compartment, a top) -> the
same plus owner (the entity's noun), and b_y is the box of that entity; variant 'ground' -> ground ('table' / 'floor'), b."""
from ..common.coords import fmt_box

from ..common.answer_styles import position_phrase
from .base import cand, unique_visible, by_name, target, visible, support, noun_counts, best_support

QTYPE, STATUS = "relation", "main"
PROMPT = "In {frame}, on which thing can I find the {noun}? Point out its position in form of bounding box."


def candidates(frame, episode, rng):
    out = []; B = by_name(frame); vis = {e["name"]: e for e in visible(frame)}; names = episode["entities"]
    for e in unique_visible(frame):
        x = e["name"]
        if e["kind"] != "object" or frame.get("held") == x:
            continue
        n = e["noun"]; cnt = noun_counts(frame); bs = best_support(frame, x, names)
        if bs:
            prep, y, ph, atom = bs
            if y not in vis or cnt[B[y]["noun"]] != 1:
                continue
            b = fmt_box(vis[y]["bbox_1000"]); P = prep.capitalize(); yn = B[y]["noun"]
            if ph != yn:                 # a part of y ('the top drawer of the wooden cabinet'): the box is the box of y, and says so
                out.append(cand(QTYPE, PROMPT, {"noun": n}, f"{P} the {ph}; the {yn} is at {b}.",
                                [f"The {n} is {prep} the {ph}; the {yn} is at {b}.", f"{P} the {ph}. The {yn} is at {b}."], [target(e), target(vis[y])],
                                predicate={"pred": atom["pred"], "args": atom["args"]}, key=x, subtype="support", variant="region",
                                slots={"prep": prep, "support": ph, "owner": yn, "b_y": b, "b": fmt_box(e["bbox_1000"]), "pos_y": position_phrase(vis[y]["bbox_1000"])}))
                continue
            out.append(cand(QTYPE, PROMPT, {"noun": n}, f"{P} the {ph}, which is at {b}.",
                                 [f"The {n} is {prep} the {ph}, which is at {b}.", f"{P} the {ph} at {b}."], [target(e), target(vis[y])],
                                 predicate={"pred": atom["pred"], "args": atom["args"]}, key=x, subtype="support", variant="support",
                                 slots={"prep": prep, "support": ph, "b_y": b, "b": fmt_box(e["bbox_1000"]), "pos_y": position_phrase(vis[y]["bbox_1000"])}))
        elif frame["contacts"].get(x) in (["__table__"], ["__floor__"]):
            g = frame["contacts"][x][0].strip("_")
            out.append(cand(QTYPE, PROMPT, {"noun": n}, f"On the {g}.", [f"The {n} is on the {g}."], [target(e)],
                                 predicate={"pred": "OnTable" if g == "table" else "OnFloor", "args": [x]}, key=x, subtype="ground", variant="ground",
                                 slots={"ground": g, "b": fmt_box(e["bbox_1000"])}))
    return out
