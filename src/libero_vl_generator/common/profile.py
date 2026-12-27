"""Output profile: everything that depends on the model the data is written for, in one JSON file.

    {"name": "...",
     "formats": {"<format>": {"share": 0.4,                      # mix of the prompt formats over a set
                              "images": ["base", "wrist"],       # the images of the user turn, in order
                              "prefix": "# Base View\n<image>\n# Left-Wrist View\n<image>\n",   # text before the question
                              "view": "the Base View",           # how a question names the base image
                              "frame": "the Base View",          # ... in 'in {frame}' wordings
                              "view2": "the Left-Wrist View"}},  # how it names the wrist image (two-image formats only)
     "box": {"scale": 1000, "decimals": 0,                       # coordinates are x / width * scale
             "template": "({x1}, {y1}, {x2}, {y2})",             # how a box is written in an answer
             "hint": "(x1, y1, x2, y2)"},                        # how a question names that format
     "record": {"messages": "conversations", "role": "from", "content": "value", "user": "human", "assistant": "gpt"},
     "forbidden_answer_prefixes": ["<cot"]}                      # an answer starting like this is an error

The first format is the canonical one (pool.jsonl, default gate set). A format without "view2" shows one image; the
wrist-view question types are never written in it. The built-in profile below is `configs/profiles/xiaomi_robotics.json`;
`use(path)` switches the process to another one (build_vl.py --profile). VIEW, PREFIX, SHARE and IMAGES are filled in
place, so modules that imported them see the active profile."""
from __future__ import annotations

import copy
import json
from pathlib import Path

PROFILE_DIR = Path(__file__).resolve().parents[3] / "configs" / "profiles"
_HEAD = "The following observations are captured from multiple views.\n"
_TWO = "# Base View\n<image>\n# Left-Wrist View\n<image>\n"
BUILTIN = {
    "name": "xiaomi_robotics",
    "formats": {
        "two_view_intro": {"share": 0.4, "images": ["base", "wrist"], "prefix": _HEAD + _TWO, "view": "the Base View", "frame": "the Base View", "view2": "the Left-Wrist View"},
        "two_view_named": {"share": 0.3, "images": ["base", "wrist"], "prefix": _TWO, "view": "the Base View", "frame": "the Base View", "view2": "the Left-Wrist View"},
        "two_view_plain": {"share": 0.2, "images": ["base", "wrist"], "prefix": "<image>\n<image>\n", "view": "the first image", "frame": "the first image", "view2": "the second image"},
        "one_view": {"share": 0.1, "images": ["base"], "prefix": "<image>\n", "view": "the image", "frame": "this frame"},
    },
    "box": {"scale": 1000, "decimals": 0, "template": "({x1}, {y1}, {x2}, {y2})", "hint": "(x1, y1, x2, y2)"},
    "record": {"messages": "conversations", "role": "from", "content": "value", "user": "human", "assistant": "gpt"},
    "forbidden_answer_prefixes": ["<cot"],
}
DEFAULT_HINT = BUILTIN["box"]["hint"]      # the literal the question pools in prompts/ use

ACTIVE: dict = {}
VIEW: dict = {}        # format -> {view, frame[, view2]}
PREFIX: dict = {}      # format -> text before the question
SHARE: dict = {}       # format -> share of the set
IMAGES: dict = {}      # format -> ["base"] | ["base", "wrist"]


def validate(p: dict) -> dict:
    p = copy.deepcopy(p)
    if not p.get("formats"):
        raise ValueError("profile: no formats")
    for name, f in p["formats"].items():
        f.setdefault("images", ["base", "wrist"] if "view2" in f else ["base"]); f.setdefault("frame", f.get("view"))
        if not isinstance(f.get("prefix"), str) or not f.get("view") or "share" not in f:
            raise ValueError(f"profile format {name}: prefix, view and share are needed")
        if f["images"] not in (["base"], ["base", "wrist"]):
            raise ValueError(f"profile format {name}: images must be ['base'] or ['base', 'wrist']")
        if ("view2" in f) != (f["images"] == ["base", "wrist"]):
            raise ValueError(f"profile format {name}: 'view2' goes with the two images ['base', 'wrist'], and only with them")
    tot = sum(float(f["share"]) for f in p["formats"].values())
    if tot <= 0:
        raise ValueError("profile: the format shares sum to 0")
    for f in p["formats"].values():          # shares that already sum to 1 are kept bit-exact (ties of the format mix are compared exactly)
        f["share"] = float(f["share"]) if abs(tot - 1.0) < 1e-9 else float(f["share"]) / tot
    if sum(f["share"] for f in p["formats"].values() if "view2" in f) == 0 and any("view2" in f for f in p["formats"].values()):
        raise ValueError("profile: the two-image formats all have share 0; remove them or give one a share")
    given = p.get("box") or {}
    if given.get("template", BUILTIN["box"]["template"]) != BUILTIN["box"]["template"] and "hint" not in given:
        raise ValueError("profile box: a template needs its hint (how a question names that format)")
    box = {**BUILTIN["box"], **given}
    if box["scale"] < 100 and int(box.get("decimals", 0)) == 0:
        raise ValueError(f"profile box: scale {box['scale']} with 0 decimals cannot tell boxes apart; set decimals (e.g. 3)")
    if any("{" + k + "}" not in box["template"] for k in ("x1", "y1", "x2", "y2")):
        raise ValueError("profile box.template must contain {x1}, {y1}, {x2} and {y2}")
    p["box"] = box; p["record"] = {**BUILTIN["record"], **(p.get("record") or {})}
    p["forbidden_answer_prefixes"] = list(p.get("forbidden_answer_prefixes") or [])
    for pre in p["forbidden_answer_prefixes"]:
        if pre and p["box"]["template"].startswith(pre):
            raise ValueError(f"profile: the box template starts with the forbidden answer prefix {pre!r}")
    p.setdefault("name", "custom")
    return p


def use(profile=None) -> dict:
    """Activate a profile: None = the built-in one, a dict, a path, or the name of a file in configs/profiles/."""
    if profile is None:
        p = BUILTIN
    elif isinstance(profile, dict):
        p = profile
    else:
        path = Path(profile)
        if not path.exists() and (PROFILE_DIR / f"{profile}.json").exists():
            path = PROFILE_DIR / f"{profile}.json"
        if not path.exists():
            raise SystemExit(f"output profile {profile!r} not found: give a json file or one of {sorted(q.stem for q in PROFILE_DIR.glob('*.json'))}")
        p = json.load(open(path))
    p = validate(p)
    ACTIVE.clear(); ACTIVE.update(p)
    for d in (VIEW, PREFIX, SHARE, IMAGES):
        d.clear()
    for name, f in p["formats"].items():
        VIEW[name] = {k: f[k] for k in ("view", "frame", "view2") if k in f}
        PREFIX[name] = f["prefix"]; SHARE[name] = f["share"]; IMAGES[name] = list(f["images"])
    return ACTIVE


def canonical() -> str:
    return next(iter(PREFIX))


def two_view(fmt: str) -> bool:
    return "view2" in VIEW[fmt]


def has_two_view() -> bool:
    return any("view2" in v for v in VIEW.values())


def box_text(b1000) -> str:
    """A box given in 0-1000 integers, written the profile's way."""
    box = ACTIVE["box"]; s, d = box["scale"], int(box.get("decimals", 0))
    def v(x):
        y = x * s / 1000.0
        return str(int(round(y))) if d == 0 else f"{y:.{d}f}"
    out = box["template"]                    # plain replacement: the template may hold braces of its own
    for k, x in zip(("x1", "y1", "x2", "y2"), b1000):
        out = out.replace("{" + k + "}", v(x))
    return out


def question_text(q: str) -> str:
    """Question pools name the box format by the built-in hint; other profiles substitute their own."""
    h = ACTIVE["box"]["hint"]
    return q if h == DEFAULT_HINT else q.replace(DEFAULT_HINT, h)


VIEW_KEYS = ("view", "frame", "view2")


def fill_views(text: str, fmt: str) -> str:
    """Replace the view placeholders of a filled question / answer with the format's phrases. Plain replacement: the
    text may hold braces of its own (a box template such as {"bbox_2d": [...]}, an instruction)."""
    for k, v in VIEW[fmt].items():
        text = text.replace("{" + k + "}", v)
    left = [k for k in VIEW_KEYS if "{" + k + "}" in text]
    if left:
        raise KeyError(f"format {fmt!r} has no phrase for {left} in {text!r}")
    return text


def cap(text: str) -> str:
    """First letter upper-case, except when the text starts with box text (a template such as 'box(...)' stays as it is)."""
    box = ACTIVE["box"]
    for lit in (box["template"].split("{")[0], box["hint"]):
        if lit[:1].isalpha() and text.startswith(lit):
            return text
    return text[:1].upper() + text[1:]


def check_answer(ans: str) -> None:
    for pre in ACTIVE["forbidden_answer_prefixes"]:
        if ans.lstrip().startswith(pre):
            raise ValueError(f"answer starts with {pre!r}, which the profile {ACTIVE['name']!r} forbids")


def to_record(rec: dict) -> dict:
    """The internal record (conversations / from / value / human / gpt) with the profile's keys and role names."""
    r = ACTIVE["record"]
    if r == BUILTIN["record"]:
        return rec
    out = {k: v for k, v in rec.items() if k != "conversations"}
    turns = [{r["role"]: r["user"] if t["from"] == "human" else r["assistant"], r["content"]: t["value"]} for t in rec["conversations"]]
    return {**{k: out[k] for k in ("id", "source", "qtype", "format", "images") if k in out}, r["messages"]: turns,
            **{k: v for k, v in out.items() if k not in ("id", "source", "qtype", "format", "images")}}


def turns(rec: dict) -> tuple[str, str]:
    """(user text, assistant text) of a record: the internal form (conversations / value) or the active profile's keys."""
    r = ACTIVE["record"]
    for mk, ck in (("conversations", "value"), (r["messages"], r["content"])):
        v = rec.get(mk)
        if isinstance(v, list) and len(v) == 2 and all(isinstance(t, dict) and ck in t for t in v):
            return v[0][ck], v[1][ck]
    raise KeyError(f"no conversation under 'conversations' or {r['messages']!r} / {r['content']!r}: was the set written with another "
                   "output profile? (the tools read <dir>/profile.json)")


def question_of(rec: dict) -> str:
    """The question without the format's prefix."""
    q = turns(rec)[0]; pre = PREFIX.get(rec.get("format"), "")
    return q[len(pre):] if pre and q.startswith(pre) else q.split("<image>\n")[-1]


use(None)
