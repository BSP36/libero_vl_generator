"""yn_pred: BDDL On / In as yes/no. GT: env._eval_predicate at the frame.
yes:no is balanced over the set by the selector (key 'yes' / 'no'). Only unique nouns; negatives only between
entities that are both visible (so the question is about things in the image). Plus On(x, table|floor) from the contact
list (see below).

The predicates are grouped by how the question SAYS them (facts.phrase_truths: 'on the stove' = On(x, stove) and
On(x, stove cook region); the renderer evaluates In and On for every region and they can disagree); a group whose value is
ambiguous is not asked (the first predicate of a group alone would answer 'No.' for a bowl on the cook region).
Answer slots (facts only): b_x = the x box, b_y = the box of y when y names the entity itself (a drawer / compartment / top
phrase gets no box: the box would be the whole cabinet), where = x's actual support / container ('No'
answers; omitted when it would read like the asked relation)."""
from ..common import facts
from .base import cand, noun_counts, by_name, visible, yn_alts, ground_surface

QTYPE, STATUS = "yn_pred", "main"
PROMPT = "Is the {x} {prep} the {y}? Answer yes or no."


def _slots(frame, episode, x, vals, yes, y_owner=None) -> dict:
    s = {"b_x": facts.box_of(frame, x)}
    if y_owner and vals["y"] == facts.noun(y_owner):       # the owner's box is the box of y only when y IS the owner
        s["b_y"] = facts.box_of(frame, y_owner)            # ('stove' for its cook region; not 'top drawer of the cabinet')
    if not yes:
        s["where"] = facts.where_unless(frame, episode, x, vals["prep"], vals["y"])
    return {k: v for k, v in s.items() if v}


def candidates(frame, episode, rng):
    out = []; cnt = noun_counts(frame); B = by_name(frame); vis = {e["name"] for e in visible(frame)}; seen = set()
    truths = facts.phrase_truths(frame, episode); owners_true = {}; inside = set()
    for (x, pr, _), g in truths.items():
        if g["value"]:
            owners_true.setdefault(x, set()).add(g["owner"])
            if pr == "in":
                inside.add((x, g["owner"]))
    for (x, prep, ph), g in truths.items():
        o = g["owner"]
        if g["value"] is None or x not in vis or cnt[B[x]["noun"]] != 1 or frame.get("held") == x:
            continue
        if o not in vis or cnt[B[o]["noun"]] != 1:
            continue
        vals = {"x": B[x]["noun"], "prep": prep, "y": ph}; q = PROMPT.format(**vals)
        if q in seen:
            continue
        seen.add(q)
        yes = bool(g["value"])                          # the deciding predicate of the group (phrase_truths)
        if yes and (not facts.resting(frame, x) or (prep == "on" and ph == B[o]["noun"] and (x, o) in inside)):
            continue        # true by position only (still carried or falling); 'on the basket' is not said of what is in it
        if not yes and ph == B[o]["noun"] and (o in frame["contacts"].get(x, []) or o in owners_true.get(x, ())):
            continue        # 'on the wine rack?' is not asked while x rests on the rack off-centre or on one of its regions
        p = next((dict(q0) for q0 in frame["predicates"] if q0["args"] == g["args"] and bool(q0["value"]) == yes),
                 {"pred": prep.capitalize(), "args": g["args"], "value": yes})
        out.append(cand(QTYPE, PROMPT, vals, "Yes." if yes else "No.", yn_alts(yes), predicate=p, answer_yn="yes" if yes else "no",
                        key="yes" if yes else "no", slots=_slots(frame, episode, x, vals, yes, o), variant="yes" if yes else "no"))
    # On(x, table / floor) from the contact list (not a BDDL predicate: the start frames of LIBERO tasks have almost no true On / In pair,
    # so without this the type is ~100 % 'no'). yes = x touches only the ground surface; no = x is held or rests on an entity.
    g = ground_surface(frame)
    for x in sorted(vis):
        if x not in episode["objects"] or cnt[B[x]["noun"]] != 1:
            continue
        c = frame["contacts"].get(x, [])
        if c == [f"__{g}__"] and frame.get("held") != x:
            yes = True
        elif frame.get("held") == x or (c and all(not y.startswith("__") for y in c)):
            yes = False
        else:
            continue
        vals = {"x": B[x]["noun"], "prep": "on", "y": g}
        out.append(cand(QTYPE, PROMPT, vals, "Yes." if yes else "No.", yn_alts(yes),
                        predicate={"pred": "OnTable" if g == "table" else "OnFloor", "args": [x], "value": yes, "source": "contacts"},
                        answer_yn="yes" if yes else "no", key="yes" if yes else "no", slots=_slots(frame, episode, x, vals, yes),
                        variant="yes" if yes else "no"))
    return out
