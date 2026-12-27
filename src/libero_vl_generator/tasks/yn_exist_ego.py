"""yn_exist_ego: is the X visible in the Left-Wrist View (wrist). Scene-unique nouns only. yes = >= MIN_VISIBLE px in the
wrist label map; no = an entity of the scene with 0 wrist px (preferred: one visible in the base view), else a LIBERO
object absent from the scene. Entities with 1 .. MIN_VISIBLE-1 wrist px are not asked (ambiguous). Never in a one-image format.

answer slots (facts only): yes: b = the wrist box (Left-Wrist View coordinates, coords_view = wrist), where = the
object's support / container; no (subtype scene): scene_noun = the noun (the entity IS in the scene, so 'not visible in
{view2}' is the fact), where, visible2 = the nouns visible in the wrist view; no (subtype absent): absent_noun = the noun
('there is no X in the scene'), scene, visible2. The two 'no' cases never share a template."""
from ..common import facts
from .base import cand, ents, noun_counts, yn_alts, MIN_VISIBLE
from .yn_exist import absent_pool

QTYPE, STATUS, EGO = "yn_exist_ego", "main", True
PROMPT = "Is the {noun} visible in {view2}? Answer yes or no."


def _clean(s: dict) -> dict:
    return {k: v for k, v in s.items() if v}


def candidates(frame, episode, rng):
    cnt = noun_counts(frame); base = {e["name"]: e["visible_px"] for e in ents(frame)}; out = []; no = []
    vis2 = facts.visible_list(frame, "wrist")
    for e in ents(frame, "wrist"):
        n = e["noun"]
        if cnt.get(n, 0) != 1:
            continue
        w = facts.where(frame, episode, e["name"]) if e.get("kind") == "object" else None
        if e["visible_px"] >= MIN_VISIBLE:
            out.append(cand(QTYPE, PROMPT, {"noun": n}, "Yes.", yn_alts(True), answer_yn="yes", key="yes", subtype="visible", coords_view="wrist",
                            slots=_clean({"b": facts.box_of(frame, e["name"], "wrist"), "where": w}), variant="yes"))
        elif e["visible_px"] == 0:
            no.append((base.get(e["name"], 0) < MIN_VISIBLE, n, w))
    if no:
        best = min(no)[0]
        out += [cand(QTYPE, PROMPT, {"noun": n}, "No.", yn_alts(False), answer_yn="no", key="no", subtype="scene", coords_view="wrist",
                     slots=_clean({"scene_noun": n, "where": w, "visible2": vis2}), variant="no")
                for f, n, w in sorted(no) if f == best]
    else:
        allnouns = {e["noun"] for e in ents(frame)}; scene = facts.scene_kind(episode)
        out += [cand(QTYPE, PROMPT, {"noun": n}, "No.", yn_alts(False), answer_yn="no", key="no", subtype="absent", coords_view="wrist",
                     slots=_clean({"absent_noun": n, "scene": scene, "visible2": vis2}), variant="no")
                for n in rng.sample(absent_pool(allnouns), 2)]
    return out
