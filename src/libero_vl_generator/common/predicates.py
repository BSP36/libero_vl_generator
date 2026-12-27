"""BDDL goal atoms and regions -> English (pure string logic).

Region names are '<entity>_<suffix>' (e.g. 'wooden_cabinet_1_top_region', 'basket_1_contain_region',
'flat_stove_1_cook_region'); the owning entity is the longest entity-name prefix."""
from __future__ import annotations

import re

from .lex import noun, category

TABLE_REGION = re.compile(r"(^|_)(main_table|kitchen_table|living_room_table|study_table|table)_")


def owner(region: str, entities: list[str]) -> str | None:
    hits = [e for e in entities if region == e or region.startswith(e + "_")]
    return max(hits, key=len) if hits else None


def is_table_region(region: str) -> bool:
    return bool(TABLE_REGION.search(region)) or region.startswith("floor_") or region.endswith("_init_region")


def region_phrase(region: str, entities: list[str]) -> str | None:
    """'wooden_cabinet_1_top_region' -> 'top drawer of the wooden cabinet'; None if the region is not owned by an entity."""
    e = owner(region, entities)
    if e is None:
        return None
    n = noun(e); suf = region[len(e) + 1:] if region != e else ""
    suf = re.sub(r"_region$", "", suf)
    cat = category(e)
    if suf in ("", "contain", "cook", "heating", "heat"):
        return n
    if "cabinet" in cat and suf in ("top", "middle", "bottom"):
        return f"{suf} drawer of the {n}"
    m = re.fullmatch(r"(front|back|left|right)_contain", suf)
    if m:
        return f"{m.group(1)} compartment of the {n}"
    if suf == "top_side":
        return f"top of the {n}"
    if suf in ("top", "bottom") and "shelf" in cat:
        return f"{suf} layer of the {n}"
    return f"{suf.replace('_', ' ')} of the {n}"


def target_phrase(arg: str, entities: list[str]) -> str:
    return noun(arg) if arg in entities else (region_phrase(arg, entities) or arg.replace("_", " "))


def atom_phrase(atom: list[str], entities: list[str]) -> str:
    """One BDDL goal atom -> imperative sentence."""
    p = atom[0].lower(); args = atom[1:]
    if p == "on":
        return f"Put the {noun(args[0])} on the {target_phrase(args[1], entities)}."
    if p == "in":
        return f"Put the {noun(args[0])} in the {target_phrase(args[1], entities)}."
    if p == "open":
        return f"Open the {target_phrase(args[0], entities)}."
    if p == "close":
        return f"Close the {target_phrase(args[0], entities)}."
    if p == "turnon":
        return f"Turn on the {target_phrase(args[0], entities)}."
    if p == "turnoff":
        return f"Turn off the {target_phrase(args[0], entities)}."
    return " ".join(atom) + "."


def instruction_text(lang: str) -> str:
    """BDDL :language -> instruction as quoted in prompts (first letter upper case, no final period)."""
    t = lang.strip().rstrip(".")
    return t[:1].upper() + t[1:]
