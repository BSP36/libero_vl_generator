"""Noun dictionary: BDDL category -> the noun phrase LIBERO instructions use.

Covers the object and fixture categories of LIBERO. A pretrained VLM names objects by appearance ("silver bowl",
"blue box"); teaching the instruction nouns is one of the goals of the co-training data, so this table is
normative for every question and answer. Entries whose appearance does not match the name are listed in
APPEARANCE_MISMATCH."""
from __future__ import annotations

import re

LEX = {
    "akita_black_bowl": "black bowl", "white_bowl": "white bowl", "glazed_rim_porcelain_ramekin": "ramekin", "cookies": "cookie box",
    "plate": "plate", "flat_stove": "stove", "wooden_cabinet": "wooden cabinet", "white_cabinet": "white cabinet",
    "wine_bottle": "wine bottle", "wine_rack": "wine rack", "cream_cheese": "cream cheese box", "bowl_drainer": "bowl drainer",
    "moka_pot": "moka pot", "microwave": "microwave", "white_yellow_mug": "yellow and white mug", "porcelain_mug": "white mug",
    "red_coffee_mug": "red mug", "alphabet_soup": "alphabet soup", "tomato_sauce": "tomato sauce", "ketchup": "ketchup", "milk": "milk",
    "orange_juice": "orange juice", "bbq_sauce": "bbq sauce", "salad_dressing": "salad dressing", "chocolate_pudding": "chocolate pudding",
    "butter": "butter", "basket": "basket", "wooden_tray": "wooden tray", "desk_caddy": "desk caddy", "black_book": "black book",
    "yellow_book": "yellow book", "white_storage_box": "white storage box", "wooden_two_layer_shelf": "wooden shelf",
    "chefmate_8_frypan": "frying pan", "new_salad_dressing": "salad dressing",
    "dining_set_group": "dining set", "short_cabinet": "cabinet", "wooden_shelf": "wooden shelf", "popcorn": "popcorn box",
    "short_fridge": "fridge", "window": "window", "faucet": "faucet",
}

# Categories whose rendered appearance differs from the LIBERO name (a pretrained VLM says "silver bowl",
# "small blue box"). The LIBERO names are used anyway.
APPEARANCE_MISMATCH = {
    "akita_black_bowl": "rendered dark grey / silver",
    "alphabet_soup": "small blue-red can (a VLM may say 'small blue box')",
    "cream_cheese": "flat blue-white box",
    "butter": "small blue-white box",
    "wooden_cabinet": "instructions often say just 'cabinet'",
    "flat_stove": "black cooktop",
}

# The absent object of a "no" answer of yn_exist is drawn from this pool (objects of other LIBERO scenes).
# Furniture and appliances are left out: the backdrop of a scene can show a cooktop or cabinets that are not entities.
NOT_ABSENT = ("window", "faucet", "dining_set_group", "short_fridge", "flat_stove", "wooden_cabinet", "white_cabinet", "short_cabinet",
              "microwave", "wooden_two_layer_shelf", "wooden_shelf")
LIBERO_OBJECT_POOL = sorted({v for k, v in LEX.items() if k not in NOT_ABSENT})


def category(name: str) -> str:
    """BDDL entity name -> category ('akita_black_bowl_1' -> 'akita_black_bowl')."""
    return re.sub(r"_\d+$", "", name)


def noun(name: str) -> str:
    c = category(name)
    return LEX.get(c, c.replace("_", " "))


def plural(n: str) -> str:
    """English plural of a noun phrase (last word only)."""
    head, _, last = n.rpartition(" ")
    if last.endswith(("s", "x", "ch", "sh")):
        p = last + "es" if not last.endswith("s") else last
    elif last.endswith("y") and len(last) > 1 and last[-2] not in "aeiou":
        p = last[:-1] + "ies"
    else:
        p = last + "s"
    return (head + " " + p) if head else p


# Uncountable product names: listed without an article in captions ("butter", not "a butter").
MASS_NOUNS = {"butter", "milk", "ketchup", "tomato sauce", "alphabet soup", "salad dressing", "orange juice", "bbq sauce",
              "chocolate pudding", "cream cheese"}


def article(n: str) -> str:
    if n in MASS_NOUNS:
        return n
    return ("an " if n[:1].lower() in "aeiou" else "a ") + n


NUMBER_WORDS = {2: "two", 3: "three", 4: "four", 5: "five"}


def counted(n: str, k: int) -> str:
    """'a black bowl' / 'two black bowls'."""
    if k > 1 and n in MASS_NOUNS:
        return f"{NUMBER_WORDS.get(k, str(k))} packs of {n}"
    return article(n) if k == 1 else f"{NUMBER_WORDS.get(k, str(k))} {plural(n)}"


def join_list(items: list[str]) -> str:
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]
