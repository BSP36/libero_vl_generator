"""Per-set budget (docs/question_types.md).

Frames per episode: t0, the first grasp (fallback: the mid frame of tasks without a lift), the first place when
present (>= MIN_PLACE_GAP before the end), the terminal frame and the 2 seeded random interior frames -> 5-6 frames.
Questions: 3-4 per frame, EPISODE_TARGET (~20) per episode. A type appears at most once per frame; ground1 / ground1_ego at
most MAX_PER_EPISODE times per episode (5 / 3, different objects); every other type may recur on other frames, but the same
(question, answer) is not repeated within an episode.
Type share over the set: TARGET_SHARE (+ MINOR_SHARE inside the same budget) by a largest-deficit rule (random tie-break);
yes:no of every yes/no type is balanced by the same rule on the answer key; relation 'On the table/floor.' answers are
capped at GROUND_MAX (2/3) of the relation samples (real support preferred; without one the slot goes to another type).
ground1 and ground1_ego prefer the object the other one asked about on the same frame (view pairing, a preference).
Prompt format per sample: FORMAT_SHARE by a largest-deficit rule stratified per type (each type gets the mix); the Ego
View types (EGO_TYPES) use the mix renormalised over the two-image formats (never the one-image format)."""
from __future__ import annotations

from collections import Counter

from . import EGO_TYPES

# target shares (sum 1.0)
TARGET_SHARE = {"ground1": 0.25, "relation": 0.17, "yn_pred": 0.12, "task_progress": 0.13, "groundN": 0.07, "caption": 0.08,
                "ground_gripper": 0.04, "ground1_ego": 0.08, "yn_exist_ego": 0.03, "both_views": 0.03}
MINOR_SHARE = {"yn_exist": 0.02, "yn_left": 0.02}
SHARE = {**{t: v * (1 - sum(MINOR_SHARE.values())) for t, v in TARGET_SHARE.items()}, **MINOR_SHARE}
MAX_PER_EPISODE = {"ground1": 5, "ground1_ego": 3}      # other types: once per frame, no repeated (question, answer)
GROUND_MAX = 2 / 3                                       # relation table / floor answers <= 2/3 of relation
PAIR_TYPES = {"ground1": "ground1_ego", "ground1_ego": "ground1"}
YN_TYPES = ("yn_pred", "task_progress", "yn_exist", "yn_left", "yn_exist_ego")
from ..common.profile import SHARE as FORMAT_SHARE, two_view  # noqa: E402  (the active profile's format mix)


def ego_share(share: dict) -> dict:
    """The mix renormalised over the two-image formats (wrist-view types)."""
    two = {f: v for f, v in share.items() if two_view(f)}; tot = sum(two.values())
    return {f: v / tot for f, v in two.items()}
EPISODE_TARGET = 20
CAP_MIN, CAP_MAX = 3, 4
MIN_PLACE_GAP = 5                                # a place frame this close to the terminal frame is the terminal frame


def episode_frames(frames: list[dict], rng=None, state: dict | None = None) -> list[dict]:
    """[t0, grasp | mid, (place), final, interior...] of one episode's captured frames, in frame order."""
    k = {}
    for f in frames:
        k.setdefault(f["kind"], []).append(f)
    one = {x: v[0] for x, v in k.items()}
    out = [one["t0"]] + [one[x] for x in ("grasp", "mid") if x in one][:1]
    if "place" in one and "final" in one and one["final"]["frame"] - one["place"]["frame"] >= MIN_PLACE_GAP:
        out.append(one["place"])
    if "final" in one:
        out.append(one["final"])
    out += k.get("interior", [])
    return sorted(out, key=lambda f: f["frame"])


def capacities(n_frames: int, rng) -> list[int]:
    """CAP_MIN .. CAP_MAX questions per frame, EPISODE_TARGET in total where possible (random frames get the extra one)."""
    caps = [CAP_MIN] * n_frames
    extra = min(max(EPISODE_TARGET - CAP_MIN * n_frames, 0), (CAP_MAX - CAP_MIN) * n_frames)
    for i in rng.sample(range(n_frames), extra):
        caps[i] += 1
    return caps


class Selector:
    def __init__(self, rng, share=SHARE):
        self.rng = rng; self.share = share
        self.counts = Counter(); self.total = 0
        self.yn = {t: Counter() for t in YN_TYPES}; self.rel = Counter()

    # --- answer-key balance ---------------------------------------------------------------------------------------
    def need(self, t: str) -> str | None:
        if t in self.yn:
            return "yes" if self.yn[t]["yes"] <= self.yn[t]["no"] else "no"
        if t == "relation":            # largest deficit: 'ground' only while under GROUND_MAX of the relation samples
            return "ground" if not self.ground_full() and self.rel["ground"] < GROUND_MAX * sum(self.rel.values()) else "support"
        return None

    def ground_full(self) -> bool:
        return self.rel["ground"] + 1 > GROUND_MAX * (sum(self.rel.values()) + 1) + 1e-9

    @staticmethod
    def side(c) -> str | None:
        return c.answer_yn if c.answer_yn else c.subtype

    def imbalanced(self, t: str) -> bool:
        if t in self.yn:
            return abs(self.yn[t]["yes"] - self.yn[t]["no"]) >= 1
        return False

    @staticmethod
    def bddl_yes(cs: list) -> list:
        """yn_pred 'yes' from a BDDL predicate (on / in an entity or region), preferred over On(x, table) from contacts."""
        return [c for c in cs if c.answer_yn == "yes" and c.predicate and "source" not in c.predicate]

    def pick(self, cs: list, t: str, pair: set | None = None):
        n = self.need(t); side = [c for c in cs if self.side(c) == n] or cs
        if t == "yn_pred" and n == "yes":
            side = self.bddl_yes(side) or side
        if pair:
            side = [c for c in side if c.key in pair] or side
        c = self.rng.choice(side)
        if t in self.yn:
            self.yn[t][c.answer_yn] += 1
        elif t == "relation":
            self.rel[c.subtype] += 1
        return c

    # --- one episode ---------------------------------------------------------------------------------------------
    def episode(self, ep: dict, frames: list[tuple[dict, dict]]) -> list[tuple[dict, dict, object]]:
        """frames: [(frame, {qtype: [Candidate]})] already chosen by episode_frames -> [(episode, frame, Candidate)]."""
        caps = capacities(len(frames), self.rng); used_ep = Counter(); used_fr = [set() for _ in frames]; out = []
        keys = {t: set() for t in MAX_PER_EPISODE}; asked = set(); fr_keys = [dict() for _ in frames]
        def usable(i, t):
            cs = [c for c in (frames[i][1].get(t) or []) if (t, c.question, c.answer) not in asked]
            if t == "relation" and self.ground_full():
                cs = [c for c in cs if c.subtype != "ground"]       # no real support left -> the slot goes to another type
            return [c for c in cs if c.key not in keys[t]] if t in keys else cs
        def paired(i, t):
            return fr_keys[i].get(PAIR_TYPES.get(t), set())
        for _ in range(sum(caps)):
            opts = {}
            for t in self.share:
                if t in MAX_PER_EPISODE and used_ep[t] >= MAX_PER_EPISODE[t]:
                    continue
                fs = [i for i in range(len(frames)) if caps[i] > 0 and t not in used_fr[i] and usable(i, t)]
                if fs:
                    opts[t] = fs
            if not opts:
                break
            # a yes/no type whose needed answer exists nowhere in this episode waits (unless nothing else is left)
            ok = {t: fs for t, fs in opts.items()
                  if not (self.imbalanced(t) and not any(self.side(c) == self.need(t) for i in fs for c in usable(i, t)))}
            ok = ok or opts
            # minor types only while under their share (a hard cap; a frame stays below capacity rather than overflow)
            ok = {t: fs for t, fs in ok.items() if t not in MINOR_SHARE or self.share[t] * (self.total + 1) - self.counts[t] > 0}
            if not ok:
                break
            deficit = {t: self.share[t] * (self.total + 1) - self.counts[t] for t in ok}
            best = max(deficit.values()); t = self.rng.choice(sorted(x for x in ok if deficit[x] >= best - 1e-9))
            n = self.need(t); fs = ok[t]
            good = [i for i in fs if n is None or any(self.side(c) == n for c in usable(i, t))] or fs
            if t == "yn_pred" and n == "yes":
                good = [i for i in good if self.bddl_yes(usable(i, t))] or good
            if t in PAIR_TYPES:                          # view pairing: same object as the other grounding type on that frame
                good = [i for i in good if any(c.key in paired(i, t) for c in usable(i, t))] or good
            top = max(caps[i] for i in good); i = self.rng.choice([i for i in good if caps[i] == top])
            c = self.pick(usable(i, t), t, paired(i, t))
            if t in keys:
                keys[t].add(c.key)
            fr_keys[i].setdefault(t, set()).add(c.key); asked.add((t, c.question, c.answer))
            out.append((ep, frames[i][0], c)); self.counts[t] += 1; self.total += 1; used_ep[t] += 1; used_fr[i].add(t); caps[i] -= 1
        return out


def format_share(qtype: str) -> dict:
    return ego_share(FORMAT_SHARE) if qtype in EGO_TYPES else FORMAT_SHARE


def assign_formats(sel: list, rng, share=None) -> list[str]:
    """Prompt format per selected sample: largest deficit within the sample's type, then over the set, random tie.
    Wrist-view types draw from the mix without the one-image formats."""
    share = FORMAT_SHARE if share is None else share
    per = {}; glob = Counter(); out = []
    order = list(range(len(sel))); rng.shuffle(order); fmt = [None] * len(sel)
    for j in order:
        t = sel[j][2].qtype; c = per.setdefault(t, Counter()); n = sum(c.values())
        sh = ego_share(share) if t in EGO_TYPES else share
        d = {f: (sh[f] * (n + 1) - c[f], share[f] * (sum(glob.values()) + 1) - glob[f]) for f in sh}
        best = max(d.values()); f = rng.choice(sorted(f for f in sh if d[f] == best))
        fmt[j] = f; c[f] += 1; glob[f] += 1
    return fmt


def select(episodes: list[tuple[dict, list[tuple[dict, dict]]]], rng) -> list[tuple[dict, dict, object]]:
    """episodes: [(episode, [(frame, {qtype: [Candidate]}) for every captured frame])] in a fixed order."""
    s = Selector(rng); out = []
    for ep, fc in episodes:
        byid = {(fr["frame"], fr["kind"]): (fr, cs) for fr, cs in fc}
        chosen = episode_frames([fr for fr, _ in fc], rng)
        out += s.episode(ep, [byid[(f["frame"], f["kind"])] for f in chosen])
    return out


# --- gate sets (docs/question_types.md): grounding / yes-no questions on held-out episodes -----------------------------------------
GATE_QUOTA = {"ground1": 100, "groundN": 20, "yn_exist": 30, "yn_left": 30, "yn_pred": 20}           # default gate set
GATE_HELDOUT_QUOTA = {"ground1": 50, "ground1_ego": 50, "ground_gripper": 50, "both_views": 50}         # configs/gate_heldout_wording.json


def select_gate(episodes: list[tuple[dict, list[tuple[dict, dict]]]], rng, quota=GATE_QUOTA) -> list[tuple[dict, dict, object]]:
    """Every captured frame is usable. Per type: round-robin over episodes (random frame / candidate), yes:no alternating,
    no duplicate (episode, frame, question). A type short of candidates passes its rest to ground1."""
    out = []; seen = set(); short = 0
    for t, q in quota.items():
        pools = []
        for ep, fc in episodes:
            cs = [(ep, fr, c) for fr, cd in fc for c in cd.get(t, [])]
            rng.shuffle(cs); pools.append(cs)
        got = 0; want = "yes"; stalled = 0
        while got < q and stalled < len(pools) + 1:
            progressed = False
            for cs in pools:
                if got >= q:
                    break
                cand = [x for x in cs if (x[0]["episode_id"], x[1]["frame"], x[2].question) not in seen]
                if t in YN_TYPES:
                    cand = [x for x in cand if x[2].answer_yn == want] or []
                if not cand:
                    continue
                x = cand[0]; seen.add((x[0]["episode_id"], x[1]["frame"], x[2].question)); out.append(x); got += 1; progressed = True
                if t in YN_TYPES:
                    want = "no" if want == "yes" else "yes"
            stalled = 0 if progressed else stalled + 1
            if not progressed and t in YN_TYPES:
                want = "no" if want == "yes" else "yes"
        short += q - got
    # top up with ground1 if some type was short
    if short:
        rest = [(ep, fr, c) for ep, fc in episodes for fr, cd in fc for c in cd.get("ground1", [])
                if (ep["episode_id"], fr["frame"], c.question) not in seen]
        rng.shuffle(rest); out += rest[:short]
    return out
