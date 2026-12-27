"""ground_gripper: box of the robot gripper in the base view. GT: the `__gripper__` entity of the agentview
label map (gripper0_* bodies: hand + fingers, after the 8 px component filter), >= MIN_VISIBLE px, not cut by >= 3 borders.
Answer slots: b, pos (3x3 grid phrase or None), held ('the black bowl' / 'a black bowl' when the frame's held object
is set, else None)."""
from ..common.coords import fmt_box
from ..common.answer_styles import position_phrase
from ..common.lex import article
from .base import cand, cam, target, borders, by_name, noun_counts, MIN_VISIBLE

QTYPE, STATUS = "ground_gripper", "main"
PROMPT = "Where is the robot gripper in {view}? Please provide the bounding box in format (x1, y1, x2, y2)."
ANSWER = "The robot gripper is the object in {b}."
NOUN = "robot gripper"


def candidates(frame, episode, rng):
    g = next((e for e in cam(frame)["entities"] if e["name"] == "__gripper__"), None)
    if not g or not g.get("bbox_px") or g["visible_px"] < MIN_VISIBLE or borders(g["bbox_px"]) >= 3:
        return []
    b = fmt_box(g["bbox_1000"]); t = dict(target(g), noun=NOUN); held = None
    if frame.get("held") and frame["held"] in by_name(frame):
        hn = by_name(frame)[frame["held"]]["noun"]; held = "the " + hn if noun_counts(frame)[hn] == 1 else article(hn)
    return [cand(QTYPE, PROMPT, {}, ANSWER.format(b=b), [f"The gripper is the object in {b}.", f"The robot gripper is located at {b}.", b], [t], key="gripper",
                 slots={"b": b, "pos": position_phrase(g["bbox_1000"]), "held": held})]
