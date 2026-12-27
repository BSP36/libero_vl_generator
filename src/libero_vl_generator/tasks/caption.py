"""caption: short factual template: visible entities left to right, every true On / In pair
among unique nouns, and the held object. Prompt as in the Xiaomi-Robotics-0 report, Fig. 7.
Answer slots: a_surface ('a table' / 'the floor'), surface, be ('is' / 'are'), items (left to right), rest (the
support / held sentences, each with a leading space; '' when none). Styles vary the frame sentence, never the facts."""
from ..common.lex import counted, join_list, article
from ..common.facts import resting

from .base import cand, visible, noun_counts, by_name, support, ground_surface, best_support

QTYPE, STATUS = "caption", "main"
PROMPT = "Provide a detailed description of everything in {view}."


def candidates(frame, episode, rng):
    vis = sorted((e for e in visible(frame) if e["name"] != frame.get("held")), key=lambda e: (e["bbox_1000"][0] + e["bbox_1000"][2]))
    if not vis:
        return []
    cnt = noun_counts(frame); B = by_name(frame); names = episode["entities"]
    if any(e["kind"] == "object" and not resting(frame, e["name"]) for e in vis):
        return []                    # an object in the air that is not the held one (falling, or lifted with it): no true sentence for it
    order, k = [], {}
    for e in vis:
        k[e["noun"]] = k.get(e["noun"], 0) + 1
        if e["noun"] not in order:
            order.append(e["noun"])
    items = [counted(n, k[n]) for n in order]
    g = ground_surface(frame)
    s = [f"A robot arm is above {'a table' if g == 'table' else 'the floor'}. On the {g} there {'is' if len(items) == 1 and k[order[0]] == 1 else 'are'} {join_list(items)}."]
    alt = [f"A robot arm is above {'a table' if g == 'table' else 'the floor'} with {join_list(items)}."]
    vn = {e["name"] for e in vis}; sup = {}
    for e in vis:
        x = e["name"]
        if e["kind"] != "object":
            continue
        bs = best_support(frame, x, names)
        if bs and bs[1] in vn and cnt[B[bs[1]]["noun"]] == 1:
            sup[(e["noun"], bs[0], bs[2])] = sup.get((e["noun"], bs[0], bs[2]), 0) + 1
        elif bs and cnt[e["noun"]] != 1:
            return []                # an instance on a support that cannot be named: 'two bowls on the table' would mislead
    for (n, prep, where), q in sup.items():      # 'The plate is ...' / one of several: 'One black bowl is ...' / 'Two moka pots are ...'
        who = f"The {n} is" if cnt[n] == 1 else f"One {n} is" if q == 1 else f"{counted(n, q).capitalize()} are"
        s.append(f"{who} {prep} the {where}.")
    if frame.get("held"):
        hn = B[frame["held"]]["noun"]
        s.append(f"The robot is holding {'the ' + hn if cnt[hn] == 1 else article(hn)}.")       # one of two black bowls: 'a black bowl'
    seq = [e["noun"] for e in vis]          # left to right; a noun whose instances are apart has no single place in the order
    runs = sum(1 for i, n in enumerate(seq) if i == 0 or seq[i - 1] != n)
    slots = {"a_surface": "a table" if g == "table" else "the floor", "surface": g, "be": "is" if len(items) == 1 and k[order[0]] == 1 else "are",
             "items": join_list(items), "items_lr": join_list(items) if runs == len(order) else None, "rest": "".join(" " + x for x in s[1:])}
    return [cand(QTYPE, PROMPT, {}, " ".join(s), [" ".join(alt + s[1:])], key="caption", slots=slots)]
