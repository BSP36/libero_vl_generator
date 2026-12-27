"""yn_exist (minor type): is there an X. yes = visible entity; no = a LIBERO object category absent from the scene.

An absent noun must not be a generic name of a scene noun ('cabinet' when the scene has a 'wooden cabinet':
'there is no cabinet' would be false). Answer slots (facts only): b = the box of the noun's single instance, count = 'two
black bowls' when every instance is visible, where = the instance's support / container, scene = kitchen / living room /
study from the BDDL, visible = the visible nouns of the view ('No' answers, phrased 'I can see ...')."""
from ..common import facts
from ..common.lex import LIBERO_OBJECT_POOL, counted
from .base import cand, visible, ents, yn_alts

QTYPE, STATUS = "yn_exist", "minor"
PROMPT = "Is there a {noun} in {view}? Answer yes or no."     # 'a {noun}' is article-corrected by prompts.fill


def absent_pool(allnouns: set[str]) -> list[str]:
    """LIBERO object nouns absent from the scene and not a generic name of a scene noun."""
    return [n for n in LIBERO_OBJECT_POOL if n not in allnouns and not any(a.endswith(" " + n) for a in allnouns)]


def _yes_slots(frame, episode, n, scene):
    inst = [e for e in ents(frame) if e["noun"] == n]; s = {"scene": scene}
    if len(inst) == 1:
        s["b"] = facts.box_of(frame, inst[0]["name"])
        if inst[0]["kind"] == "object":
            s["where"] = facts.where(frame, episode, inst[0]["name"])
    else:
        k = facts.visible_count(frame, n)
        s["count"] = counted(n, k) if k and k > 1 else None
    return {k: v for k, v in s.items() if v}


def candidates(frame, episode, rng):
    present = sorted({e["noun"] for e in visible(frame)}); allnouns = {e["noun"] for e in ents(frame)}; scene = facts.scene_kind(episode)
    out = [cand(QTYPE, PROMPT, {"noun": n}, "Yes.", yn_alts(True), answer_yn="yes", key="yes",
                slots=_yes_slots(frame, episode, n, scene), variant="yes") for n in present]
    no = {k: v for k, v in {"scene": scene, "visible": facts.visible_list(frame)}.items() if v}
    for n in rng.sample(absent_pool(allnouns), 2):
        out.append(cand(QTYPE, PROMPT, {"noun": n}, "No.", yn_alts(False), answer_yn="no", key="no", slots=dict(no), variant="no"))
    return out
