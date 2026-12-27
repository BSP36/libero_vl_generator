"""Question-wording pools: prompts/<qtype>.json = {"qtype", "placeholders", "train",
"heldout"} (task_progress: train_<sub> / heldout_<sub> for sub in task / atom_put / atom_state). train[0] is the
canonical wording. Generation draws uniformly from `train` with a per-sample rng; `heldout` is used only by gate sets.
prompt_id = "<qtype>:<index>" (train), "<qtype>:h<index>" (heldout); sub-pools "<qtype>:<sub>:<index>" / ":h<index>".

A pool entry is either a string or {"text": "...", "style": "short" | "sentence" |
"explain"}: a wording that asks for an answer style (e.g. "Reply with the bounding box only." -> short). `pool()` returns the
plain strings; `style_of(qtype, sub, prompt_id)` returns the tag (None when untagged or the pool file is missing); the writer
passes it to answer_styles.choose as `forced`. train[0] keeps the canonical text (a tag on it is allowed).

A missing pool file falls back to the task module's canonical wording alone (index 0) with a warning. The answer
template is never taken from here (one canonical answer per type)."""
from __future__ import annotations

import json
import re
import string
import warnings
from pathlib import Path

from . import profile
from .lex import article

PROMPT_DIR = Path(__file__).resolve().parents[3] / "prompts"
VIEW_KEYS = ("view", "frame", "view2")
SPLITS = ("canonical", "train", "heldout")
TAGS = ("short", "sentence", "explain")      # question style tags (a subset of answer_styles.STYLES)
_cache: dict = {}       # qtype -> {"raw": file dict, "text": {pool key: [str]}, "style": {pool key: [str | None]}} or None


def reset_cache(prompt_dir: Path | None = None) -> None:
    """Forget loaded pools (tests); optionally point the loader at another directory."""
    global PROMPT_DIR
    _cache.clear()
    if prompt_dir is not None:
        PROMPT_DIR = Path(prompt_dir)


def fields(w: str) -> set[str]:
    return {f for _, f, _, _ in string.Formatter().parse(w) if f}


def _entry(p: Path, k: str, i: int, e) -> tuple[str, str | None]:
    """A pool entry -> (text, style tag or None); ValueError on a malformed entry or a bad tag."""
    if isinstance(e, str):
        return e, None
    if not isinstance(e, dict) or set(e) != {"text", "style"}:
        raise ValueError(f"{p}: {k}[{i}] must be a string or {{'text', 'style'}}: {e!r}")
    if not isinstance(e["text"], str) or not e["text"].strip():
        raise ValueError(f"{p}: {k}[{i}] has an empty text")
    if e["style"] not in TAGS:
        raise ValueError(f"{p}: {k}[{i}] style {e['style']!r} not in {TAGS}")
    return e["text"], e["style"]          # train[0] may be tagged (caption's canonical wording says "detailed");
                                          # the canonical split (pool.jsonl, canonical gate sets) ignores tags and keeps the canonical answer


def _load(qtype: str) -> dict | None:
    if qtype not in _cache:
        p = PROMPT_DIR / f"{qtype}.json"
        if not p.exists():
            warnings.warn(f"prompt pool {p} missing: using the canonical wording of tasks/{qtype}.py only", stacklevel=3)
            _cache[qtype] = None
        else:
            d = json.loads(p.read_text())
            if d.get("qtype") != qtype:
                raise ValueError(f"{p}: qtype {d.get('qtype')!r} != {qtype!r}")
            ph = set(d.get("placeholders", [])) | set(VIEW_KEYS)
            text, style = {}, {}
            for k, v in d.items():
                if k.startswith(("train", "heldout")):
                    if not isinstance(v, list) or not v:
                        raise ValueError(f"{p}: {k} must be a non-empty list")
                    ent = [_entry(p, k, i, e) for i, e in enumerate(v)]
                    for w, _ in ent:
                        if not fields(w) <= ph:
                            raise ValueError(f"{p}: {k} wording uses undeclared placeholders {fields(w) - ph}: {w!r}")
                    text[k], style[k] = [w for w, _ in ent], [t for _, t in ent]
            _cache[qtype] = {"raw": d, "text": text, "style": style}
    return _cache[qtype]


def _key(qtype: str, sub: str | None, split: str) -> str:
    return split if sub is None else f"{split}_{sub}"


def pool(qtype: str, sub: str | None, split: str) -> list[str] | None:
    """The wording list (plain strings) of (qtype, sub) for split 'train' / 'heldout'; None when the pool file is missing."""
    d = _load(qtype)
    if d is None:
        return None
    key = _key(qtype, sub, split)
    if key not in d["text"]:
        raise KeyError(f"prompts/{qtype}.json has no {key!r}")
    return d["text"][key]


def style_of(qtype: str, sub: str | None, prompt_id: str) -> str | None:
    """Style tag of the wording `prompt_id` ('<qtype>[:<sub>]:<index>' or ':h<index>', as made by prompt_id());
    None when the wording is untagged or the pool file is missing (canonical fallback)."""
    parts = prompt_id.split(":")
    want = [qtype] + ([sub] if sub is not None else [])
    if parts[:-1] != want:
        raise ValueError(f"prompt_id {prompt_id!r} does not belong to ({qtype!r}, {sub!r})")
    idx = parts[-1]
    split, num = ("heldout", idx[1:]) if idx.startswith("h") else ("train", idx)
    if not num.isdigit():
        raise ValueError(f"bad prompt_id index in {prompt_id!r}")
    d = _load(qtype)
    if d is None:
        return None
    key = _key(qtype, sub, split)
    if key not in d["style"]:
        raise KeyError(f"prompts/{qtype}.json has no {key!r}")
    tags = d["style"][key]
    if int(num) >= len(tags):
        raise IndexError(f"{prompt_id!r}: {key} has {len(tags)} wordings")
    return tags[int(num)]


def prompt_id(qtype: str, sub: str | None, index: int, split: str) -> str:
    i = f"h{index}" if split == "heldout" else str(index)
    return f"{qtype}:{i}" if sub is None else f"{qtype}:{sub}:{i}"


def choose(qtype: str, sub: str | None, canonical: str, split: str = "canonical", rng=None) -> tuple[str, str]:
    """-> (prompt_id, template). 'canonical' = train[0] (pool.jsonl, tests); 'train' = uniform draw with rng;
    'heldout' = uniform draw from heldout (gate sets only; a missing pool is an error there)."""
    if split not in SPLITS:
        raise ValueError(split)
    ws = pool(qtype, sub, "heldout" if split == "heldout" else "train")
    if ws is None:
        if split == "heldout":
            raise FileNotFoundError(f"heldout wordings for {qtype} need prompts/{qtype}.json")
        return prompt_id(qtype, sub, 0, "train"), canonical
    if split == "canonical":
        if ws[0] != canonical:
            warnings.warn(f"prompts/{qtype}.json {sub or ''} train[0] differs from the module canonical: {ws[0]!r} vs {canonical!r}", stacklevel=2)
        return prompt_id(qtype, sub, 0, "train"), ws[0]
    i = rng.randrange(len(ws))
    return prompt_id(qtype, sub, i, split), ws[i]


_A_NOUN = re.compile(r"\b([Aa])n? \{noun\}")


def fill(template: str, values: dict, views: dict | None = None) -> str:
    """Fill the content placeholders; view placeholders are filled from `views` or kept as '{view}' etc. for the
    writer. 'a {noun}' is article-corrected (lex.article: 'an' before a vowel, bare mass nouns)."""
    if "noun" in values:
        def art(m):
            a = article(values["noun"])
            return a[:1].upper() + a[1:] if m.group(1) == "A" else a
        template = _A_NOUN.sub(lambda m: art(m).replace("{", "{{").replace("}", "}}"), template)
    v = {k: "{" + k + "}" for k in VIEW_KEYS}
    v.update(views or {}); v.update(values)
    missing = fields(template) - set(v)
    if missing:
        raise KeyError(f"no value for {missing} in {template!r}")
    out = template.format(**v)
    return profile.cap(out)
