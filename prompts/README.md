# Wording pools

The questions and answers are written from the JSON files in this directory. Edit them to change the wording; the
tests (`pytest -q tests`) check every rule below.

## Question wordings: `<qtype>.json`

```
{"qtype": "ground1", "placeholders": ["noun", "view"], "train": [<entry>, ...], "heldout": [<entry>, ...]}
<entry> = "wording" | {"text": "wording", "style": "short" | "sentence" | "explain"}
```

- `train[0]` is the canonical wording. Training samples draw uniformly from `train`; `heldout` wordings are used only
  by gate sets. Each pool has at least 25 train and 5 heldout wordings.
- An entry tagged with a style is a wording that asks for that kind of answer ("Reply with the bounding box only.");
  the answer is then written in that style.
- `task_progress.json` has three pools: `train_task` / `heldout_task`, `train_atom_put` / `heldout_atom_put`,
  `train_atom_state` / `heldout_atom_state`.
- `meta.prompt_id` of a sample is `<qtype>:<index>` (`<qtype>:h<index>` for heldout; `task_progress:<sub>:<index>`), so
  append new wordings at the end and do not reorder existing ones.

Placeholders, filled with `str.format`:

| placeholder | filled with |
|---|---|
| `{noun}`, `{plural}`, `{x}`, `{y}` | object names; "a {noun}" is corrected to "an" where needed |
| `{prep}`, `{region}`, `{state}`, `{instr}` | on / in, a target phrase, opened / closed / turned on / turned off, the instruction |
| `{view}`, `{frame}` | how the prompt format names the base image |
| `{view2}` | how it names the wrist image; only in the wrist-view types |

Write `(x1, y1, x2, y2)` where a wording names the box format; an output profile with another format substitutes its own.

Rules: plain ASCII English, at most two sentences, no markdown. No duplicates within or across pools. A wording must
not ask for another answer format than the type's (a grounding question never asks to describe, a yes / no question
never asks "which one"). Wrist-view types name `{view2}` in every wording.

## Answer styles: `answers/<qtype>.json`

```
{"qtype": "ground1", "placeholders": ["noun", "b", "pos", "neighbour"],
 "styles": {"sentence": [...], "short": [...], "explain": [...], "conversational": [...]},
 "weights": {"sentence": 35, "short": 20, "explain": 25, "conversational": 20}}
```

- `styles.sentence[0]` is the canonical answer. `weights` is optional (the values shown are the default).
- A style is a list of templates, or `{"<variant>": [...]}` where the answer depends on the case: `yes` / `no` for the
  yes / no types, `support` / `ground` for `relation`, `none` / `one` / `list` for `both_views`, `one` / `many` for `groundN`.
- A template is used only when every placeholder in it has a value for that question. A fact that is not available (no
  neighbouring object, for example) removes the templates that need it, so a template never has to hedge.
- State a fact only through a placeholder (`{pos}`, `{neighbour}`, `{held}`, ...), never as fixed text: a template must
  be true for every question it can be applied to. Coordinates appear only as the given `{b}` / `{boxes}` text.
- Yes / no answers start with `Yes` or `No`.
- Optional keys: `"subs": {"<sub>": {"styles": {...}}}` for types with sub-pools (`task_progress`), and
  `"forced_slots": {"<style>": ["<placeholder>", ...]}`: when a question wording asks for that style, only templates
  that use all of these placeholders are eligible.

## Adding a question type

Add `src/libero_vl_generator/tasks/<qtype>.py` (a `candidates(frame, episode, rng)` function), register it in
`tasks/__init__.py`, give it a share in `TARGET_SHARE` of `tasks/select.py` (and add a yes / no type to `YN_TYPES`),
write its two pool files here, and add its canonical wording to the tables at the top of `tests/test_prompt_pools.py`.
