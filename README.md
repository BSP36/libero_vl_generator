<h1 align="center">libero_vl_generator</h1>

<p align="center">
  <b>Vision-language co-training data for VLA models, generated from LIBERO episodes.</b><br>
  Grounding, spatial relations, yes / no questions, captions and task progress, with every label read from the
  simulator. No model and no annotator in the loop.
</p>

<p align="center">
  <img alt="license: Apache-2.0" src="https://img.shields.io/badge/license-Apache--2.0-blue">
  <img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10%2B-3776ab">
  <img alt="benchmark: LIBERO" src="https://img.shields.io/badge/benchmark-LIBERO-orange">
  <img alt="12 question types" src="https://img.shields.io/badge/question%20types-12-lightgrey">
</p>

<p align="center">
  <img src="docs/assets/samples.png" width="100%" alt="Generated samples of eight question types, each with its image, question and answer">
</p>

<p align="center"><sub>
  Samples generated from the public <a href="https://github.com/Lifelong-Robot-Learning/LIBERO">LIBERO</a> demonstrations,
  for eight of the twelve question types. The boxes are drawn here for illustration; in the data they appear only as
  numbers in the answers.
</sub></p>

## Why

Fine-tuning a vision-language-action model on robot actions alone tends to wear down its language model: it stops
answering questions, and it stops telling apart the objects the instructions name. Mixing a small share of
vision-language samples of the *same scenes* into every batch counters this. This tool writes those samples from LIBERO
episodes: bounding boxes come from the MuJoCo segmentation render, relations and progress from the BDDL predicates the
benchmark itself evaluates.

## How it works

<p align="center">
  <img src="docs/assets/architecture.svg" width="100%" alt="Pipeline: input, replay, ground truth, questions">
</p>

1. **Replay.** The episode is replayed open-loop in an environment built from its BDDL file, and a few key frames are
   captured from both cameras. Episodes that do not reach their goal are skipped.
2. **Ground truth.** Boxes are the visible pixels of each object in the segmentation render; relations and task progress
   are the BDDL predicates the benchmark itself evaluates. Nothing is estimated.
3. **Questions.** Each question type proposes candidates on every frame; a budget keeps about 20 per episode, written
   with a wording, an answer style and a prompt format drawn from editable pools.

## What it generates

Twelve question types (all of them, with their ground truth: [docs/question_types.md](docs/question_types.md)):

| type | example question | example answer |
|---|---|---|
| ground1 | Where is the plate in the Base View? Please provide the bounding box in format (x1, y1, x2, y2). | The plate is the object in (121, 656, 309, 797). |
| ground1_ego | In the second image, where is the black bowl? | The black bowl is the object in (312, 0, 559, 121). |
| groundN | What are the bounding boxes for the black bowls in the Base View? | a list of boxes |
| ground_gripper | Where is the robot gripper in the Base View? | The robot gripper is the object in (…). |
| relation | In the Base View, on which thing can I find the black bowl? | On the stove, which is at (…). |
| yn_pred | Is the cream cheese box in the top drawer of the wooden cabinet? | No. The cream cheese box is on the table. |
| task_progress | Has the task 'Put the bowl on the plate' been completed? | No, not yet: the black bowl still has to be put on the plate. |
| caption | Provide a detailed description of everything in the Base View. | A robot arm is above a table. On the table there are … |
| both_views | Which objects are visible in both the Base View and the Left-Wrist View? | a list of nouns |
| yn_exist, yn_exist_ego, yn_left | Is there a moka pot in the Base View? | Yes. / No. (+ a grounded reason) |

- Frames per episode: the start, the first grasp, the first place, the end and two random interior frames; about 20
  questions per episode, balanced over the types and over yes / no.
- Each type has ≥ 25 question wordings (plus held-out wordings for evaluation) and four answer styles (full sentence,
  value only, explained, conversational); edit the JSON files in [`prompts/`](prompts/README.md) to change them.
- By default the samples follow the conventions of the Xiaomi-Robotics VLMs: boxes as integers 0–1000,
  `(x1, y1, x2, y2)`; the two-view prompt head (`# Base View` / `# Left-Wrist View`) mixed with plainer prompt formats;
  LLaVA-style records `{"images": [...], "conversations": [{"from": "human", ...}, {"from": "gpt", ...}], "meta": {...}}`.
  All of this is one config file: see [Other models](#other-models).

> **Image orientation.** Images are stored the way LIBERO policies see them: the simulator render turned by 180 degrees.
> Compared with the scene itself this is a mirror image, so "the left plate" of a LIBERO instruction can be on the right
> of the picture. Boxes and the words left / right in generated positions always refer to the stored image; instructions
> and region names are quoted unchanged. Details: [docs/data_format.md](docs/data_format.md#output-directory).

## Install

```
git clone https://github.com/BSP36/libero_vl_generator.git && cd libero_vl_generator
pip install -e .
```

Install in editable mode as shown: the package reads `prompts/` and `configs/` from the repository.

The render stage additionally needs [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and its simulator stack
(robosuite, MuJoCo, bddl) in the same environment, and PyTorch to read LIBERO's init files. This package needs
Python >= 3.10 and numpy >= 1.26, which is newer than the environment the LIBERO README sets up; a combination that works
is Python 3.10, numpy 1.26, robosuite 1.4.0, mujoco 3.x, bddl 3.6.0, with the LIBERO clone on `PYTHONPATH`. Run
`python -c "import libero.libero"` once first (a fresh LIBERO asks where its data lives), and set `MUJOCO_GL=egl` on a
headless machine. Generating samples from frames that are already rendered, the QA sheets and the tests need no simulator.

## Quick start

From the public LIBERO demonstrations (`<datasets>/<suite>/<task>_demo.hdf5`):

```
python scripts/make_episode_list.py demos --hdf5-dir <datasets> --bddl-root <LIBERO>/libero/libero/bddl_files \
    --suites libero_spatial libero_object libero_goal libero_10 --demos-per-task 5 --out episodes.jsonl
python scripts/build_vl.py --out out/demo_set --episodes episodes.jsonl --workers 4     # render + generate
python scripts/qa_sheet.py --dir out/demo_set                                           # contact sheets with the boxes drawn
```

From BDDL files and initial states alone (no demonstration; one frame per episode):

```
python scripts/make_episode_list.py inits --init-root <LIBERO>/libero/libero/init_files \
    --bddl-root <LIBERO>/libero/libero/bddl_files --suites libero_10 --states-per-task 5 --out inits.jsonl
python scripts/build_vl.py --out out/init_set --episodes inits.jsonl
```

Output: `out/<set>/samples.jsonl`, `frames/<episode>/…png`, `replay_check.csv`, `pool.jsonl`, `counts.md`,
`profile.json`, `qa/` ([docs/data_format.md](docs/data_format.md#output-directory)). A few `FAIL goal not reached`
lines are normal: not every demonstration reaches its goal when replayed open-loop, and those episodes are skipped. The
robosuite and Gym warnings each worker prints are harmless. Use one output directory per episode list; for large sets
see `scripts/run_mass.sh` (resumable render, then generate and QA).

## Your own episodes

The input is a list with one JSON object per line. An episode is a **BDDL file and an initial simulator state**, plus —
optionally — the actions that were executed from it:

```
{"bddl": "tasks/put_the_bowl_in_the_basket.bddl", "npz": "episodes/ep0007.npz", "meta": {"generator": "my_planner"}}
```

with `init_state` (flattened MuJoCo state), optional `actions` (T, 7), and optional `fixture_names` / `fixture_pos` /
`fixture_quat` in the npz. New tasks need nothing else: the nouns come from the object categories of the BDDL file
(`common/lex.py`), and the questions from its predicates and goal. All entry kinds and keys:
[docs/data_format.md](docs/data_format.md).

## Other models

Prompt layout, view names, box format and record keys are set by an **output profile**, a JSON file:

```
python scripts/build_vl.py --out out/demo_set --stage generate --profile generic_messages     # or a path to your own file
```

```json
{"role": "user", "content": "<image>\n<image>\nLocate the black bowl in the first image and give its bounding box as [x1, y1, x2, y2]."}
{"role": "assistant", "content": "[461, 625, 613, 750]"}
```

A profile lists its prompt formats (text before the question, one or two images, how the views are called, share in the
mix), the box template and coordinate range, the key and role names of the record, and answer prefixes to refuse.
`configs/profiles/` has the default (`xiaomi_robotics`) and the `generic_messages` example above;
[docs/data_format.md](docs/data_format.md#output-profiles) describes every key. Rendering is independent of the
profile: render once, then run `--stage generate` per profile, each in its own `--out` with a link to the rendered
`frames/` (a generate run rewrites `samples.jsonl`).

## How labels stay exact

- The episode is replayed open-loop in an environment built from its BDDL file; a capture hook only *reads* the simulator.
- Every episode is replayed twice. It is used only if it reaches its goal and the two runs agree bit for bit.
- Labels describe the replayed simulation, never the source's own images, so they are exact even when a replay drifts
  from its recording.
- LIBERO re-draws fixture positions at every reset; when an episode carries its fixture poses they are pinned first.
- Boxes are the visible pixels of the segmentation render; objects with fewer than 100 visible pixels are not asked about;
  a noun that occurs twice in a scene is never the target of a single-object question.

On the original LIBERO demonstrations (first demonstration of each task of the four 10-task suites) 34 of 40 replays
reach their goal open-loop and are used; the others are skipped and listed in `replay_check.csv`.

## Using the data for co-training

Mix a small fraction of VL samples into every action batch, with a small loss weight, and send them through the
language-model head only. Do not add a system prompt. Keep a set of episodes out of every training list and build a gate
set from it (`--stage gate`, [docs/question_types.md](docs/question_types.md#gate-sets)) to measure what the VLM still knows after fine-tuning.

## Repository layout

```
scripts/      make_episode_list.py, build_vl.py, qa_sheet.py, run_mass.sh, make_readme_figures.py
src/libero_vl_generator/
  render/     episode sources; the replay with frame capture (the only code that touches a simulator)
  tasks/      one module per question type; the per-episode budget (select.py)
  common/     nouns, coordinates, segmentation boxes, facts, wording and answer-style pools, output profile
  writers/    jsonl records;  qa/  count tables and contact sheets
prompts/      question wordings and answer styles (JSON, editable)
configs/      output profiles (profiles/), gate-set definition
docs/         data_format.md, question_types.md; assets/ (the figures of this page)
tests/        pytest -q tests   (no simulator needed)
```

## License

Copyright 2026 BSP36. Apache-2.0, see [LICENSE](LICENSE). LIBERO, its assets and its datasets are separate works under their own licenses;
this repository contains none of them.
