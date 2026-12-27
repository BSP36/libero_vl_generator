"""Sample records (docs/data_format.md).

The prompt format of a sample (text before the question, one or two images, view names), the box text and the record
keys come from the active output profile (common/profile.py). Images are the upright 256 px base (agentview) and wrist
(eye-in-hand) views, base first; coordinates refer to the base view except for the wrist-view types
(meta.coords_view = 'wrist'), which are never written in a one-image format.

Question wording: `wording` = 'canonical' (train[0] of prompts/<qtype>.json: pool.jsonl, canonical gate sets), 'train'
(uniform draw, rng seeded by (seed, sample id)) or 'heldout' (gate sets only); meta.prompt_id = '<qtype>[:<sub>]:<index>'.

Answer style: split 'canonical' (pool.jsonl, gate sets) keeps the canonical answer (style
sentence, index 0) and the candidate's answers_alt. Otherwise the style is drawn from prompts/answers/<qtype>.json with
rng = Random(f"{seed}|{rid}|{fmt}|answer") (weights 35/20/25/20 or the file's override; a style-tagged wording forces its
style), among the templates whose slots the candidate has and whose view placeholders the format defines (a one-image
format has no {view2}); answers_alt = the canonical answer (if not drawn) + one template of each other style + the candidate's alts.
meta.answer_style / meta.answer_id = '<qtype>[:<sub>]:<style>:<index>'."""
from __future__ import annotations

import json
import random

from ..common import prompts, answer_styles
from ..tasks import REGISTRY, EGO_TYPES
from ..tasks.base import VIEW

from ..common import profile
from ..common.profile import PREFIX, IMAGES  # noqa: F401  (the active output profile; filled in place by profile.use)


def human_text(question: str, fmt: str) -> str:
    """User turn: the format's image prefix + the question with the format's view phrase. Never a system turn."""
    q = profile.question_text(profile.fill_views(question, fmt))
    return PREFIX[fmt] + profile.cap(q)


def canonical_template(c) -> str:
    m = REGISTRY[c.qtype]
    return c.template or (m.PROMPTS[c.sub] if c.sub else m.PROMPT)


def wording(c, split: str = "canonical", rng=None) -> tuple[str, str]:
    """-> (prompt_id, question with content filled and view placeholders open)."""
    if c.template is None:                      # a candidate built without a template (no pool wording): its own question, canonical
        return prompts.prompt_id(c.qtype, c.sub, 0, "train"), c.question
    pid, tpl = prompts.choose(c.qtype, c.sub, canonical_template(c), split, rng)
    return pid, prompts.fill(tpl, c.values)


_cap = profile.cap


def answer(c, fmt: str, rng=None, forced: str | None = None) -> tuple[str, str, str, list]:
    """-> (answer text, style, answer_id, answers_alt). rng None = the canonical answer and the candidate's own alts."""
    views = VIEW[fmt]; vals = {**c.values, **{k: v for k, v in (c.slots or {}).items() if v is not None}}
    avail = answer_styles.slot_names(c.values, c.slots or {}); vk = set(views)
    ch = answer_styles.choose(c.qtype, c.sub, c.variant, rng, forced=forced, available=avail, views=vk) if rng is not None else None
    if ch is None:                                    # canonical split, or no pool for this type (canonical only)
        return c.answer, "sentence", answer_styles.answer_id(c.qtype, c.sub, "sentence", 0), list(c.answers_alt)
    st, idx, tpl = ch
    def text(t):
        return _cap(profile.fill_views(answer_styles.render(t, vals), fmt))
    ans = text(tpl); alts = [] if ans == c.answer else [c.answer]
    for st2 in answer_styles.STYLES:
        if st2 == st:
            continue
        ts = answer_styles.eligible(c.qtype, c.sub, c.variant, st2, avail, vk)
        if ts:
            alts.append(text(ts[rng.randrange(len(ts))]))
    out = []
    for a in alts + list(c.answers_alt):
        if a != ans and a not in out:
            out.append(a)
    return ans, st, answer_styles.answer_id(c.qtype, c.sub, st, idx), out


def episode_meta(ep: dict) -> dict | None:
    """The free-form 'meta' dict of the episode-list entry (render/sources.py), copied to meta.episode_meta of every sample."""
    return ((ep.get("source_extra") or {}).get("meta")) or None


def record(ep: dict, fr: dict, c, fmt: str, k: int, frames_rel: str = "frames", source: str | None = None, prefix: str = "vl",
           split: str = "canonical", seed: int = 0, fixed: tuple[str, str] | None = None) -> dict:
    """fixed = (prompt_id, question) from wording(): the same wording in several formats (gate sets). source = the value of
    the record's `source` field (build_vl.py --source-name; gate sets: their config's)."""
    source = source or "libero_vl"
    profile.check_answer(c.answer)
    eid = ep["episode_id"]; base = f"{frames_rel}/{eid}/{fr['cams']['agentview']['image']}"; ego = f"{frames_rel}/{eid}/{fr['cams']['wrist']['image']}"
    if c.qtype in EGO_TYPES and not profile.two_view(fmt):
        raise ValueError(f"{c.qtype} needs the wrist image: never in the one-image format {fmt}")
    images = [base if v == "base" else ego for v in IMAGES[fmt]]
    rid = f"{prefix}_{eid}_f{fr['frame']:04d}_{c.qtype}_{k}"
    pid, q = fixed or wording(c, split, random.Random(f"{seed}|{rid}|{fmt}") if split != "canonical" else None)
    if split == "canonical":
        ans, st, aid, alts = answer(c, fmt)
    else:
        tag = getattr(prompts, "style_of", lambda *a: None)(c.qtype, c.sub, pid)
        ans, st, aid, alts = answer(c, fmt, random.Random(f"{seed}|{rid}|{fmt}|answer"), forced=tag)
    profile.check_answer(ans)
    return {
        "id": rid, "source": source, "qtype": c.qtype, "format": fmt, "images": images,
        "conversations": [{"from": "human", "value": human_text(q, fmt)}, {"from": "gpt", "value": ans}],
        "answers_alt": alts,
        "meta": {"episode_id": eid, "suite": ep["suite"], "task_id": ep["task_id"], "task_name": ep["task_name"], "demo": ep["demo"],
                 "bddl": ep["bddl"], "instruction": ep["instruction"], "frame": fr["frame"], "frame_kind": fr["kind"], "prompt_format": fmt,
                 "camera": ["agentview", "robot0_eye_in_hand"] if profile.two_view(fmt) else "agentview", "coords_view": getattr(c, "coords_view", "agentview"), "prompt_id": pid,
                 "answer_style": st, "answer_id": aid,
                 "image_size": [256, 256], "flip": "180", "image_pipeline": fr.get("image_pipeline", "native"),
                 "init_state": f"{frames_rel}/{eid}/episode.npz", "fixture_file": f"{frames_rel}/{eid}/fixtures.npz",
                 "sim_state": f"{frames_rel}/{eid}/f{fr['frame']:04d}_simstate.npy",
                 "targets": c.targets, "predicate": c.predicate, "answer_yn": c.answer_yn, "subtype": c.subtype,
                 **({"episode_meta": episode_meta(ep)} if episode_meta(ep) else {})},
    }


def write(path, recs) -> int:
    with open(path, "w") as f:
        for r in recs:
            f.write(json.dumps(profile.to_record(r), ensure_ascii=False) + "\n")
    return len(recs)
