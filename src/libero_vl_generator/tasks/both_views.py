"""both_views: which objects are visible in both the Base View and the Left-Wrist View (wrist). An entity counts when it
has >= MIN_VISIBLE px in both label maps; listed left -> right by its base-view box centre. Frames are skipped when the
answer is not exact: an entity with 1 .. MIN_VISIBLE-1 px in a view where it would decide membership, a duplicated noun
visible in both views, or more than MAX_LIST entities. Never in a one-image format.
Answer slots: variant none / one / list; names ('the plate and the cookie box', base-view left -> right), n (count
word), pos (one: the object's base-view position phrase or None)."""
from ..common.lex import join_list
from ..common.answer_styles import position_phrase
from .base import cand, ents, noun_counts, target, MIN_VISIBLE

QTYPE, STATUS, EGO = "both_views", "main", True
PROMPT = "Which objects are visible in both {view} and {view2}?"
MAX_LIST = 6
NONE = "No object is visible in both views."
COUNT = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six"}


def candidates(frame, episode, rng):
    cnt = noun_counts(frame); W = {e["name"]: e for e in ents(frame, "wrist")}; both = []
    for e in ents(frame):
        w = W.get(e["name"]); pb, pw = e["visible_px"], (w["visible_px"] if w else 0)
        if pb >= MIN_VISIBLE and pw >= MIN_VISIBLE:
            if cnt[e["noun"]] != 1:
                return []                                    # 'the black bowl' would be ambiguous
            both.append((e, w))
        elif (0 < pb < MIN_VISIBLE and pw > 0) or (0 < pw < MIN_VISIBLE and pb > 0):
            return []                                        # membership undecidable at the visibility threshold
    if len(both) > MAX_LIST:
        return []
    both.sort(key=lambda ew: (ew[0]["bbox_1000"][0] + ew[0]["bbox_1000"][2], ew[0]["name"]))
    names = [f"the {e['noun']}" for e, _ in both]
    if not names:
        ans, alts = NONE, ["None.", "There is no object visible in both views."]
    elif len(names) == 1:
        ans, alts = f"The object visible in both views is {names[0]}.", [f"Only {names[0]}."]
    else:
        ans, alts = f"The objects visible in both views are {join_list(names)}.", [join_list(names)[:1].upper() + join_list(names)[1:] + "."]
    tg = [dict(target(e), wrist={"bbox_px": w["bbox_px"], "bbox_1000": w["bbox_1000"], "visible_px": w["visible_px"]}) for e, w in both]
    var = "none" if not names else "one" if len(names) == 1 else "list"
    slots = {"names": join_list(names) if names else None, "n": COUNT.get(len(names)) if len(names) > 1 else None,
             "pos": position_phrase(both[0][0]["bbox_1000"]) if len(names) == 1 else None}
    return [cand(QTYPE, PROMPT, {}, ans, alts, tg, key=f"n{len(names)}", subtype="none" if not names else "list", coords_view="both",
                 slots=slots, variant=var)]
