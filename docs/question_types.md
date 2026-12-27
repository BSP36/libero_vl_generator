# Question types

Wordings below are the canonical ones in the default output profile; each type has at least 25 wordings in
[`prompts/`](../prompts/README.md). `(box)` stands for a box in the profile's format.

| type | question | answer | ground truth |
|---|---|---|---|
| `ground1` | Where is the {noun} in the Base View? Please provide the bounding box in format (x1, y1, x2, y2). | The {noun} is the object in (box). | segmentation box of a noun that is unique in the scene |
| `groundN` | What are the bounding boxes for the {plural} in the Base View? | a list of boxes, left to right | boxes of all instances, all visible |
| `ground_gripper` | Where is the robot gripper in the Base View? ... | The robot gripper is the object in (box). | box of the gripper bodies |
| `ground1_ego` | Where is the {noun} in the Left-Wrist View? ... | as `ground1`, in wrist-image coordinates | wrist segmentation box of a movable object |
| `relation` | In the Base View, on which thing can I find the {noun}? Point out its position in form of bounding box. | On the {support}, which is at (box). / In the top drawer of the {cabinet}; the {cabinet} is at (box). / On the table. | BDDL `On` / `In`; table or floor when the object touches nothing else |
| `yn_pred` | Is the {x} on / in the {y}? Answer yes or no. | Yes. / No. | BDDL `On` / `In`, plus table / floor contact |
| `task_progress` | Has the task '{instruction}' been completed? Answer yes or no. Also per goal atom: Has the {x} been put in the {y}? | Yes. / No. | the task's success check and its goal atoms at that frame |
| `caption` | Provide a detailed description of everything in the Base View. | A robot arm is above a table. On the table there are ... | visible objects left to right, true supports, held object |
| `both_views` | Which objects are visible in both the Base View and the Left-Wrist View? | a list of nouns | both segmentation maps |
| `yn_exist` | Is there a {noun} in the Base View? Answer yes or no. | Yes. / No. | visible object, or a LIBERO object that is not in the scene |
| `yn_exist_ego` | Is the {noun} visible in the Left-Wrist View? Answer yes or no. | Yes. / No. | wrist segmentation map |
| `yn_left` | In the Base View, is the {x} to the left of the {y}? Answer yes or no. | Yes. / No. | box centres more than 150 / 1000 apart |

Rules that keep the answers unambiguous:

- A box is the visible extent of the object. Objects with fewer than 100 visible pixels are not asked about.
- A noun that occurs twice in a scene is never the target of a single-object question (`groundN` asks for all
  instances; `yn_exist` may ask whether there is one; captions say "two black bowls" and "one black bowl is on the plate").
- "Left" and "right" in positions and in `yn_left` refer to the image. LIBERO's own instructions and region names
  ("the left plate", "the left compartment of the desk caddy") are quoted as they are, and need not agree with the image
  side: see the note on image orientation in [data_format.md](data_format.md#output-directory).
- Objects are named as LIBERO instructions name them (`common/lex.py`); synonyms appear only in `answers_alt`.
- An object is "held" when it touches the gripper and nothing but the robot. A held object is not the subject of
  `relation`, `yn_pred` asks only whether it is on the table or floor (no), and captions name it as held.
- A support ("in the basket", "on the plate") and a completed task are stated only once the object rests on the scene.
  LIBERO's predicates are positional, so they are already true while an object is still carried or falling above its
  target; those frames are not used for such answers.
- Many demonstrations end the moment the goal turns true, with the object still dropping into its container. Before
  the final frame the arm is held still (at most 30 further steps) until released objects have landed.
- Goal conditions that already hold at the start of an episode (a stove that is on from the beginning) are not asked
  about as something that "has been" done.
- When the support is a part of a fixture (a drawer, a compartment, the top of a cabinet), the box in a `relation`
  answer is the box of the whole fixture, and the answer says so.
- `yn_pred` does not ask "Is the X on the Y?" with the answer "No" while X touches Y: LIBERO's `On` also wants the
  centres aligned, so an object resting off-centre would be called "not on" it.
- A movable object cut by the top border of the image is not asked about; `ground1_ego` also skips objects whose box
  touches two or more borders of the wrist image.
- `relation` answers "On the table." / "On the floor." carry no box, whatever the wording asks for: there is no object to
  point at. They are capped at two thirds of the `relation` samples.

A thirteenth type, `ground1_alt` (another phrasing of `ground1`), is written to `pool.jsonl` only and never selected.

Answers come in four styles, drawn per sample: a full sentence, the value only, a sentence with one more grounded fact
(the position in the image, a neighbouring object, the reason of a yes / no), and a conversational reply. The weights
are 35 / 20 / 25 / 20 %, and 20 / 15 / 35 / 30 % for the five yes / no types (`weights` in `prompts/answers/<qtype>.json`).

## Frames and budget

- Captured frames of an episode: the start, the first grasp (the first frame where an object is carried at least 2 cm
  above its start; the middle of the episode when nothing is grasped), the first place,
  the end, and two random interior frames. An episode without actions has its start frame only.
- About 20 questions per episode, 3-4 per frame, each type at most once per frame, never the same question with the
  same answer twice in an episode; at most 5 `ground1` and 3 `ground1_ego` questions per episode, on different objects.
- Target share over a set: `ground1` 25, `relation` 17, `task_progress` 13, `yn_pred` 12, `caption` 8, `ground1_ego` 8,
  `groundN` 7, `ground_gripper` 4, `yn_exist_ego` 3, `both_views` 3 %. `yn_exist` and `yn_left` take 2 % each out of the
  same budget, so the ten shares above are scaled by 0.96. A type
  with too few candidates gives its share to the others; `relation` is limited by how many objects rest on something
  other than the table.
- Yes and no are balanced per type.

The shares are `TARGET_SHARE` and `MINOR_SHARE` in `tasks/select.py`.

## Gate sets

A gate set measures what a co-trained model can still do on scenes it was not trained on. Render episodes that are in no
training list into their own output directory (and pass their ids as `--exclude-file` when building training sets), then
run `build_vl.py --stage gate`:

- default: 200 questions in the canonical format and wording (`ground1` 100, `groundN` 20, `yn_exist` 30, `yn_left` 30,
  `yn_pred` 20; yes and no 1:1). A type with too few candidates passes the rest of its quota to `ground1`, with a
  warning;
- `--gate-config configs/gate_heldout_wording.json`: 50 questions each of `ground1`, `ground1_ego`, `ground_gripper` and
  `both_views`, with wordings that never occur in training sets, each written in two prompt formats.

The set is written to `<gate-name>.jsonl`, with `<gate-name>_counts.md` and `<gate-name>_profile.json`.

Suggested scoring: parse the box and count IoU >= 0.5 against `meta.targets` (`bbox_1000` there is always 0-1000,
whatever coordinate range the profile writes in the text); take the first word of a yes / no answer; compare
`both_views` answers as sets of nouns.
