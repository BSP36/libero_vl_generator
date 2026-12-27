# Data format

## Input: the episode list

`build_vl.py --episodes` reads a jsonl file with one episode per line. An episode is a **BDDL file and an initial
simulator state**, optionally with the actions executed from it. Three kinds of entry:

| entry | initial state | actions | fixture poses |
|---|---|---|---|
| `{"bddl", "npz"}` | `init_state` | `actions` (T, 7), optional | `fixture_names`, `fixture_pos`, `fixture_quat` (w, x, y, z), optional |
| `{"bddl", "hdf5", "demo"}` (a LIBERO dataset file) | `states[0]` of the demo | `actions` | read from the demo's recorded model text; `"pin_fixtures": false` skips this |
| `{"bddl", "init_file", "index"}` (a LIBERO `.pruned_init`, or `.npy`) | row `index` | none: one frame | none |

Optional keys of an entry:

| key | meaning | default |
|---|---|---|
| `episode_id` | name of the episode and of its frame directory | `<suite>__<task>__<demo>` |
| `suite`, `task_id` | copied to the samples | the BDDL's directory name, `<suite>/<task>` |
| `instruction` | a check only: it must equal the `:language` of the BDDL file, which is what the samples use | none |
| `settle_steps` | zero actions between the initial state and the first frame | 0 with actions, 10 without |
| `meta` | free-form dict, copied to `meta.episode_meta` of every sample | none |

Relative paths are resolved against the list file; lines starting with `#` are ignored. In an npz, `action` is accepted
for `actions`. An npz may also carry `ee_pos` (T, 3), the end-effector position of the
source after each action; the replay reports the largest difference on any axis (`dev_mm` in `replay_check.csv`,
`--max-dev-mm` to enforce a limit).

Fixture poses matter because LIBERO re-draws the fixtures (cabinet, stove, ...) at every reset, usually within 1-2 cm,
and a simulator state does not store them. An episode replayed on another draw can miss its grasp, so poses that come
with an episode are written into the fresh environment before the initial state is set.

An episode with actions is replayed twice and used only if it reaches its goal (`--allow-not-done` waives this) and both
runs give the same end-effector path. Labels describe the replayed simulation, never the source's own images.

## Output directory

| path | content |
|---|---|
| `samples.jsonl` | the samples, one per line |
| `frames/<episode_id>/fNNNN_agentview.png`, `fNNNN_wrist.png` | 256 px images of the captured frames (orientation: see below) |
| `frames/<episode_id>/fNNNN.json`, `*_label.npy`, `fNNNN_simstate.npy` | per-frame ground truth: boxes, predicates, contacts, label maps, simulator state |
| `frames/<episode_id>/episode.json`, `episode.npz`, `fixtures.npz` | what was replayed: initial state, actions, fixture poses |
| `replay_check.csv` | one row per episode: goal reached, steps, deviation, PASS |
| `render_errors.jsonl` | the failed episodes with their reason (appended on every run) |
| `pool.jsonl` | every candidate question, before the budget (review only; `--no-pool` skips it) |
| `counts.md`, `profile.json` | count tables, the output profile used |
| `qa/` | written by `qa_sheet.py`: contact sheets with the boxes drawn, example tables, box statistics |
| `<gate-name>.jsonl`, `<gate-name>_counts.md`, `<gate-name>_profile.json` | a gate set (`--stage gate`) |

Images follow the usual LIBERO policy convention: the simulator's render turned by 180 degrees (`image[::-1, ::-1]`).
Compared with the scene itself this is a mirror image (text on objects reads reversed), which is what a policy trained
on LIBERO data sees; all boxes and all image-space words (left, right, top) refer to this stored image.

Images are stored as a policy rendering at 128 px and upscaling would see them (`--image-pipeline r128_bilinear`, the
default); `native` keeps the sharp 256 px render. Boxes are the same in both.

## A sample

```json
{"id": "vl_<episode_id>_f0000_ground1_0", "source": "libero_vl", "qtype": "ground1", "format": "two_view_named",
 "images": ["frames/<episode_id>/f0000_agentview.png", "frames/<episode_id>/f0000_wrist.png"],
 "conversations": [
   {"from": "human", "value": "# Base View\n<image>\n# Left-Wrist View\n<image>\nWhere is the plate in the Base View? Please provide the bounding box in format (x1, y1, x2, y2)."},
   {"from": "gpt", "value": "The plate is the object in (121, 656, 309, 797)."}],
 "answers_alt": ["(121, 656, 309, 797)", "..."],
 "meta": {"episode_id": "...", "instruction": "...", "frame": 0, "frame_kind": "t0", "coords_view": "agentview",
          "prompt_id": "ground1:0", "answer_style": "sentence", "targets": [{"noun": "plate", "bbox_px": [31, 168, 79, 204], "bbox_1000": [121, 656, 309, 797]}]}}
```

- `id` is `vl_<episode_id>_f<frame>_<qtype>_<k>` (`gate_...` in a gate set).
- There are always exactly two turns and never a system turn.
- `images` are relative to the output directory, base view first.
- Boxes are `x1, y1, x2, y2` of the stored image, origin top-left, normalised to 0-1000. They refer to the first
  image, except for the wrist-view types (`meta.coords_view` = `wrist`), which refer to the second.
- `answers_alt` holds other correct answers (the other answer styles, noun synonyms), for scoring.
- `meta` holds:

  | keys | content |
  |---|---|
  | `episode_id`, `suite`, `task_id`, `task_name`, `demo`, `instruction`, `bddl`, `episode_meta` | the episode; `bddl` is the absolute local path of the BDDL file (strip it before sharing a set if that matters) |
  | `frame`, `frame_kind` | step index of the frame; `t0`, `grasp`, `mid`, `place`, `interior` or `final` |
  | `prompt_format`, `camera`, `coords_view`, `image_size`, `flip`, `image_pipeline` | how the images were made and which view the answer refers to |
  | `prompt_id`, `answer_style`, `answer_id` | the wording and the answer template that were drawn |
  | `targets`, `predicate`, `answer_yn`, `subtype` | the facts behind the answer; `targets[*].bbox_1000` is always 0-1000 |
  | `init_state`, `fixture_file`, `sim_state` | files (relative to the output directory) from which the frame can be rendered again |

## Output profiles

Everything that depends on the model the data is written for sits in one JSON file, chosen with
`build_vl.py --profile <file or name in configs/profiles/>`:

```json
{"name": "generic_messages",
 "formats": {
   "two": {"share": 0.8, "images": ["base", "wrist"], "prefix": "<image>\n<image>\n",
           "view": "the first image", "frame": "the first image", "view2": "the second image"},
   "one": {"share": 0.2, "images": ["base"], "prefix": "<image>\n", "view": "the image", "frame": "this frame"}},
 "box": {"scale": 1000, "decimals": 0, "template": "[{x1}, {y1}, {x2}, {y2}]", "hint": "[x1, y1, x2, y2]"},
 "record": {"messages": "messages", "role": "role", "content": "content", "user": "user", "assistant": "assistant"},
 "forbidden_answer_prefixes": []}
```

| key | what it sets |
|---|---|
| `formats.<name>.prefix` | the text before the question: image placeholders, view headers, a fixed prompt head |
| `formats.<name>.images` | `["base", "wrist"]` or `["base"]` |
| `formats.<name>.view`, `frame`, `view2` | how a question names the base image and the wrist image; `view2` only with two images |
| `formats.<name>.share` | the mix of the formats over a set; the first format is the canonical one (`pool.jsonl`, default gate set) |
| `box.scale`, `box.decimals` | coordinate range: 1000 and 0 give integers 0-1000; 1 and 3 give 0.000-1.000 |
| `box.template` | how a box is written in an answer, for example `<box>{x1} {y1} {x2} {y2}</box>` |
| `box.hint` | how a question names that format (replaces `(x1, y1, x2, y2)` in the wordings) |
| `record` | key and role names of the conversation in the jsonl |
| `forbidden_answer_prefixes` | an answer that starts with one of these is an error (for example the marker a model uses for action answers) |

Two profiles are shipped. `xiaomi_robotics` (the default) writes the two-view prompt head and the `(x1, y1, x2, y2)`
boxes of the Xiaomi-Robotics VLMs, in four formats mixed 40 / 30 / 20 / 10 %: the full prompt head, view headers only,
two bare images, one image. `generic_messages` is the example above. The wrist-view question types are written only in
two-image formats, and are left out when a profile has none. A gate-set config names its formats, so it belongs to a
profile (`configs/gate_heldout_wording.json` belongs to the default one).
