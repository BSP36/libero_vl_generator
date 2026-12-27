"""Count tables (markdown): samples per type x suite, yes:no balance, type share vs target; answer-style shares
per type, distinct answer skeletons (digit runs -> '#') per type and per 1k samples, grounded share of yes/no answers."""
from __future__ import annotations

import re
from collections import Counter

STYLES = ("sentence", "short", "explain", "conversational")
BARE_YN = {"Yes.", "No.", "Yes", "No"}


def skeleton(answer: str) -> str:
    """Answer with every digit run replaced by '#'."""
    return re.sub(r"\d+", "#", answer)


def answer(r: dict) -> str:
    from ..common import profile
    return profile.turns(r)[1]      # internal records and records read back from a file


def styles_md(recs: list[dict], title: str) -> str:
    """Per qtype: answer-style shares (meta.answer_style), distinct answer templates (meta.answer_id), distinct answer skeletons,
    skeletons / 1k samples; for the yes/no types the share of answers longer than a bare Yes. / No. (grounded)."""
    types = list(dict.fromkeys(r["qtype"] for r in recs)); n = len(recs)
    lines = [f"### answer styles and skeletons ({title}; skeleton = answer with digit runs -> #)", "",
             "| qtype | n | " + " | ".join(STYLES) + " | templates | skeletons | skeletons per 1k | grounded yes/no |", "|---" * (len(STYLES) + 6) + "|"]
    for t in types + ["**all**"]:
        rs = recs if t == "**all**" else [r for r in recs if r["qtype"] == t]
        st = Counter(r["meta"].get("answer_style") or "-" for r in rs); na = len({r["meta"].get("answer_id") for r in rs}); sk = len({skeleton(answer(r)) for r in rs})
        yn = [r for r in rs if r["meta"].get("answer_yn") in ("yes", "no")]
        g = f"{sum(answer(r).strip() not in BARE_YN for r in yn) / len(yn):.0%} of {len(yn)}" if yn else ""
        lines.append(f"| {t} | {len(rs)} | " + " | ".join(f"{st[s] / max(1, len(rs)):.0%}" for s in STYLES) +
                     f" | {na} | {sk} | {1000 * sk / max(1, len(rs)):.1f} | {g} |")
    return "\n".join(lines) + "\n"


def counts_md(recs: list[dict], title: str, target: dict | None = None) -> str:
    suites = sorted({r["meta"]["suite"] for r in recs}); types = list(dict.fromkeys(r["qtype"] for r in recs))
    c = Counter((r["qtype"], r["meta"]["suite"]) for r in recs); n = len(recs)
    lines = [f"### {title} ({n} samples)", "", "| qtype | " + " | ".join(suites) + " | total | share | target | yes:no |", "|---" * (len(suites) + 5) + "|"]
    for t in types:
        tot = sum(c[(t, s)] for s in suites); yn = Counter(r["meta"]["answer_yn"] for r in recs if r["qtype"] == t)
        ynr = f"{yn['yes']}:{yn['no']}" if (yn["yes"] or yn["no"]) else ""
        tg = f"{target[t]:.0%}" if target and t in target else ""
        lines.append(f"| {t} | " + " | ".join(str(c[(t, s)]) for s in suites) + f" | {tot} | {tot / n:.0%} | {tg} | {ynr} |")
    return "\n".join(lines) + "\n\n" + styles_md(recs, title)


def crosstab_md(recs: list[dict], row_key: str, col_fn, title: str, target: dict | None = None) -> str:
    """rows = recs[row_key], columns = col_fn(rec); a final 'all' row with column shares (and targets if given)."""
    rows = list(dict.fromkeys(r[row_key] for r in recs)); cols = sorted({col_fn(r) for r in recs}, key=lambda c: (list(target or {}).index(c) if target and c in target else 99, c))
    c = Counter((r[row_key], col_fn(r)) for r in recs); n = len(recs)
    lines = [f"### {title} ({n})", "", f"| {row_key} | " + " | ".join(cols) + " | total |", "|---" * (len(cols) + 2) + "|"]
    for t in rows:
        lines.append(f"| {t} | " + " | ".join(str(c[(t, k)]) for k in cols) + f" | {sum(c[(t, k)] for k in cols)} |")
    tot = {k: sum(c[(t, k)] for t in rows) for k in cols}
    lines.append("| **all** | " + " | ".join(f"{tot[k]} ({tot[k] / max(1, n):.0%})" for k in cols) + f" | {n} |")
    if target:
        lines.append("| target | " + " | ".join(f"{target[k]:.0%}" if k in target else "" for k in cols) + " | |")
    return "\n".join(lines) + "\n"
