"""Answer-style pools: prompts/answers/<qtype>.json =
{"qtype", "placeholders": [...], "styles": {<style>: <pool>}, ["subs": {<sub>: {"styles": {...}}}], ["weights": {<style>: int}],
["forced_slots": {<style>: [placeholder, ...]}]} where <pool> is a list of templates or {<variant>: list}. styles["sentence"][0] (per variant) is the canonical answer.
forced_slots: when a question wording forces <style>, only templates using all of these placeholders are eligible (e.g.
explain -> pos for "... and say which part of the image it is in"); none eligible -> the weighted draw.

Notes: `views` in choose() (templates naming a view the prompt format lacks,
i.e. `{view2}` in a one-image format, are not eligible), `slot_names()`, and the fact helpers the task modules use to fill answer slots:
`position_phrase()` (3x3 grid of the box centre, None near a grid line) and `neighbour()` (the nearest other unique visible
noun whose box is within NEAR of the target box, None otherwise). A template whose placeholder has no value (missing or None)
is not eligible, so every template is true for every candidate it is applied to. A missing pool file means: canonical answer
only (warning), like common/prompts.py."""
from __future__ import annotations

import json
import warnings
from pathlib import Path

from . import prompts
from .prompts import fields, fill

STYLES = ("sentence", "short", "explain", "conversational")
WEIGHTS = {"sentence": 35, "short": 20, "explain": 25, "conversational": 20}
ANSWER_DIR = Path(__file__).resolve().parents[3] / "prompts" / "answers"
_cache: dict = {}


def reset_cache(answer_dir: Path | None = None) -> None:
    global ANSWER_DIR
    _cache.clear()
    if answer_dir is not None:
        ANSWER_DIR = Path(answer_dir)


def _check_pool(p: Path, name: str, pool, ph: set[str]) -> None:
    lists = pool.values() if isinstance(pool, dict) else [pool]
    for ws in lists:
        if not isinstance(ws, list):
            raise ValueError(f"{p}: {name} must be a list or {{variant: list}}")
        for w in ws:
            if not isinstance(w, str) or not w.strip():
                raise ValueError(f"{p}: {name} has an empty template")
            if not fields(w) <= ph:
                raise ValueError(f"{p}: {name} uses undeclared placeholders {fields(w) - ph}: {w!r}")


def load(qtype: str) -> dict | None:
    if qtype not in _cache:
        p = ANSWER_DIR / f"{qtype}.json"
        if not p.exists():
            warnings.warn(f"answer pool {p} missing: canonical answer only for {qtype}", stacklevel=3)
            _cache[qtype] = None
        else:
            d = json.loads(p.read_text())
            if d.get("qtype") != qtype:
                raise ValueError(f"{p}: qtype {d.get('qtype')!r} != {qtype!r}")
            ph = set(d.get("placeholders", [])) | set(prompts.VIEW_KEYS)
            for block_name, block in [("styles", d.get("styles", {}))] + [(f"subs.{s}", b.get("styles", {})) for s, b in d.get("subs", {}).items()]:
                for st, pool in block.items():
                    if st not in STYLES:
                        raise ValueError(f"{p}: unknown style {st!r} in {block_name}")
                    _check_pool(p, f"{block_name}.{st}", pool, ph)
            for st, need in d.get("forced_slots", {}).items():
                if st not in STYLES or not set(need) <= ph:
                    raise ValueError(f"{p}: bad forced_slots {st!r}: {need!r}")
            for st, w in d.get("weights", {}).items():
                if st not in STYLES or not isinstance(w, (int, float)) or w < 0:
                    raise ValueError(f"{p}: bad weight {st!r}: {w!r}")
            _cache[qtype] = d
    return _cache[qtype]


def templates(qtype: str, sub: str | None, variant: str | None, style: str) -> list[str]:
    """Templates of (qtype, sub, variant, style); [] when none (missing file, style or variant)."""
    d = load(qtype)
    if d is None:
        return []
    block = d.get("subs", {}).get(sub, {}).get("styles") if sub else d.get("styles", {})
    if not block:
        block = d.get("styles", {})
    pool = block.get(style, [])
    if isinstance(pool, dict):
        pool = pool.get(variant, []) if variant is not None else []
    return list(pool)


def weights(qtype: str) -> dict:
    d = load(qtype)
    w = dict(WEIGHTS)
    if d and d.get("weights"):
        w.update(d["weights"])
    return w


def eligible(qtype: str, sub: str | None, variant: str | None, style: str, available: set[str] | None = None,
             views: set[str] | None = None) -> list[str]:
    """Templates of the style whose content placeholders are all in `available` and whose view placeholders are all in
    `views` (None = no restriction)."""
    ts = templates(qtype, sub, variant, style)
    vk = set(prompts.VIEW_KEYS)
    if available is not None:
        ts = [t for t in ts if fields(t) - vk <= available]
    if views is not None:
        ts = [t for t in ts if fields(t) & vk <= set(views)]
    return ts


def choose(qtype: str, sub: str | None, variant: str | None, rng=None, forced: str | None = None,
           available: set[str] | None = None, views: set[str] | None = None) -> tuple[str, int, str] | None:
    """-> (style, index, template) or None when the type has no pool. rng None → the canonical answer (sentence, 0).
    forced = a style tag from the question wording (honoured when that style has an eligible template). available = the
    slot / value names the candidate can fill: templates needing other placeholders are not eligible. views = the view
    placeholders the prompt format defines (a one-image format has no 'view2')."""
    def elig(st):
        return eligible(qtype, sub, variant, st, available, views)
    if load(qtype) is None:
        return None
    if rng is None:
        ts = templates(qtype, sub, variant, "sentence")
        return ("sentence", 0, ts[0]) if ts else None
    need = set((load(qtype).get("forced_slots") or {}).get(forced, []))
    forced_ts = [t for t in elig(forced) if need <= fields(t)] if forced in STYLES else []
    if forced in STYLES and forced != "short":   # a forced non-short style never answers with a template that is also a short one
        shorts = set(templates(qtype, sub, variant, "short")) | {"Yes.", "No."}
        forced_ts = [t for t in forced_ts if t not in shorts] or forced_ts
    if forced_ts:                 # a forced style uses only templates that answer what the wording asks (forced_slots)
        ts = forced_ts; i = rng.randrange(len(ts))
        return (forced, templates(qtype, sub, variant, forced).index(ts[i]), ts[i])
    w = weights(qtype); cands = [(st, elig(st)) for st in STYLES]; cands = [(st, ts) for st, ts in cands if ts and w.get(st, 0) > 0]
    if not cands:
        return None
    st = rng.choices([c[0] for c in cands], weights=[w[c[0]] for c in cands])[0]
    ts = dict(cands)[st]; t = ts[rng.randrange(len(ts))]
    return (st, templates(qtype, sub, variant, st).index(t), t)


def render(template: str, values: dict, views: dict | None = None) -> str:
    """Fill content placeholders (article fix, capitalised); {view} / {view2} stay open unless `views` is given."""
    return fill(template, values, views)


def answer_id(qtype: str, sub: str | None, style: str, index: int) -> str:
    return f"{qtype}:{style}:{index}" if sub is None else f"{qtype}:{sub}:{style}:{index}"


def slot_names(values: dict, slots: dict) -> set[str]:
    """Placeholder names a candidate can fill: its values and slots with a value (None = fact not available)."""
    return {k for d in (values, slots) for k, v in d.items() if v is not None}


# ---- fact helpers for answer slots (pure functions over frame-record entities, 0-1000 boxes) ----------------------------

GRID = (333, 667)          # 3x3 grid lines of the box centre (0-1000)
GRID_MARGIN = 20           # a centre within this distance of a grid line has no position phrase (could be read either way)
POSITION = {("top", "left"): "in the upper-left part", ("top", "mid"): "in the upper-middle part", ("top", "right"): "in the upper-right part",
            ("mid", "left"): "on the left side", ("mid", "mid"): "near the centre", ("mid", "right"): "on the right side",
            ("bot", "left"): "in the lower-left part", ("bot", "mid"): "in the lower-middle part", ("bot", "right"): "in the lower-right part"}


def _cell(v: float, names: tuple[str, str, str]) -> str | None:
    if any(abs(v - g) < GRID_MARGIN for g in GRID):
        return None
    return names[0] if v < GRID[0] else names[1] if v < GRID[1] else names[2]


COLUMN = {"left": "on the left side", "mid": "in the middle", "right": "on the right side"}     # row undecided
ROW = {"top": "in the upper part", "mid": "in the middle", "bot": "in the lower part"}              # column undecided


def position_phrase(b1000) -> str | None:
    """'in the upper-left part' / 'near the centre' / 'on the right side' ... of the box centre on a 3x3 grid of the image
    (templates add 'of {view}'). An axis whose centre is within GRID_MARGIN of a grid line is left out ('on the left side',
    'in the upper part'); None when both are."""
    cx, cy = (b1000[0] + b1000[2]) / 2, (b1000[1] + b1000[3]) / 2
    col = _cell(cx, ("left", "mid", "right")); row = _cell(cy, ("top", "mid", "bot"))
    if row and col:
        return POSITION[(row, col)]
    return COLUMN[col] if col else ROW[row] if row else None


NEAR = 40                  # max box gap (0-1000, either axis) for 'near the {neighbour}'
MAX_OVERLAP = 0.3          # boxes overlapping more than this share of the smaller box are 'on / in / behind', not 'near'


def box_gap(a, b) -> float:
    """Chebyshev gap between two boxes (0 when they touch or overlap)."""
    return max(0, b[0] - a[2], a[0] - b[2], b[1] - a[3], a[1] - b[3])


def overlap_frac(a, b) -> float:
    iw = max(0, min(a[2], b[2]) - max(a[0], b[0])); ih = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    sa = max(1, (a[2] - a[0]) * (a[3] - a[1])); sb = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return iw * ih / min(sa, sb)


def _linked(frame: dict, x: str, y: str) -> bool:
    """x and y touch (contact list) or a true On / In predicate links them (either way, regions of y included)."""
    c = frame.get("contacts", {})
    if y in c.get(x, []) or x in c.get(y, []):
        return True
    for p in frame.get("predicates", []):
        if p.get("value") and len(p["args"]) == 2:
            a, r = p["args"]
            if (a == x and r.startswith(y)) or (a == y and r.startswith(x)):
                return True
    return False


def neighbour(frame: dict, target: dict, entities: list[dict], counts: dict, min_px: int = 100) -> str | None:
    """Noun of the nearest other MOVABLE entity (kind 'object'; the target must be one too) of the same view that makes
    'the {noun} is near the {neighbour}' true and unambiguous: scene-unique noun, >= min_px visible, not the held object, not touching / supporting / containing the
    target, boxes overlapping <= MAX_OVERLAP of the smaller one, gap <= NEAR. None when there is no such entity."""
    tb = target.get("bbox_1000")
    if not tb or target.get("kind") != "object":           # movable objects only (fixtures span depth)
        return None
    best = None
    for e in entities:
        if e["name"] == target["name"] or e["name"].startswith("__") or not e.get("bbox_1000") or e.get("visible_px", 0) < min_px:
            continue
        if e.get("kind") != "object":
            continue
        if counts.get(e.get("noun"), 0) != 1 or e.get("noun") == target.get("noun") or e["name"] == frame.get("held"):
            continue
        if _linked(frame, target["name"], e["name"]) or overlap_frac(tb, e["bbox_1000"]) > MAX_OVERLAP:
            continue
        g = box_gap(tb, e["bbox_1000"])
        if g <= NEAR and (best is None or (g, e["name"]) < best[:2]):
            best = (g, e["name"], e["noun"])
    return best[2] if best else None
