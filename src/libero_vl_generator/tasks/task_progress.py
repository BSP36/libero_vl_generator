"""task_progress: has the instruction been completed at this frame. GT: the BDDL goal = env._check_success()
at the frame (the benchmark's success predicate). Multi-atom goals also get one question per goal atom
('Has the stove been turned on?'), GT = the atom's predicate at the frame (goal_truth).
Atoms naming an object whose noun occurs twice in the scene are not asked (ambiguous). 'Yes' comes from the
grasp / place frames of 2-atom tasks (first atom done) and from the place / terminal frames.

answer slots (facts only, common/facts.py; None-valued slots are omitted = templates needing them not eligible):
task: done = all goal atoms as present-state clauses (success frames), todo = the unmet atoms ('the bowl still has to be put
on the plate'), done_part = the atoms already met when the task is not complete; atoms: where = the atom object's actual
support / container ('No' put atoms), rest = the other unmet atoms when the asked atom is met but the task is not,
done_part = the other met atoms when the asked atom is not met. Lists are given only when every goal atom is phrasable."""
from ..common import facts
from ..common.lex import noun
from ..common.predicates import instruction_text, target_phrase, is_table_region
from .base import cand, yn_alts, noun_counts, preposition

QTYPE, STATUS = "task_progress", "main"
PASSIVE = {"open": "opened", "close": "closed", "turnon": "turned on", "turnoff": "turned off"}
# canonical wordings per prompt sub-pool (prompts/task_progress.json train_<sub>[0])
PROMPTS = {"task": "Has the task '{instr}' been completed? Answer yes or no.",
           "atom_put": "Has the {x} been put {prep} the {y}? Answer yes or no.",
           "atom_state": "Has the {region} been {state}? Answer yes or no."}


def atom_values(atom: list[str], names: list[str], cnt: dict) -> tuple[str, dict] | None:
    """BDDL goal atom -> (sub-pool, placeholder values); None if ambiguous or unknown."""
    p = atom[0].lower(); args = atom[1:]
    if p in ("on", "in") and len(args) == 2:
        x, y = args
        if cnt.get(noun(x), 0) != 1 or (y in names and cnt.get(noun(y), 0) != 1):
            return None
        if y not in names and is_table_region(y):        # table goal regions ('kitchen_table_milk_1_goal_region'):
            return None                                  # no faithful short phrase; the task-level question covers them
        return "atom_put", {"x": noun(x), "prep": preposition(p.capitalize(), y, names), "y": target_phrase(y, names)}
    if p in PASSIVE and len(args) == 1:
        return "atom_state", {"region": target_phrase(args[0], names), "state": PASSIVE[p]}
    return None


def atom_question(atom: list[str], names: list[str], cnt: dict) -> str | None:
    """BDDL goal atom -> canonical 'Has the X been put in the Y?' / 'Has the Y been opened?'; None if ambiguous or unknown."""
    r = atom_values(atom, names, cnt)
    return PROMPTS[r[0]].format(**r[1]) if r else None


def _lst(xs):
    return facts.join_and(xs) if xs else None


def task_slots(frame, episode, yes: bool) -> dict:
    done, todo = facts.done_atoms(frame, episode), facts.unmet_atoms(frame, episode)
    if done is None or todo is None:
        return {}
    if yes:
        s = {"done": _lst(done)} if not todo else {}             # success with an unmet atom: say nothing
    else:
        s = {"todo": _lst(todo), "done_part": _lst(done)} if todo else {}
    return {k: v for k, v in s.items() if v}


def atom_slots(frame, episode, atom, i: int, v: bool, vals: dict) -> dict:
    s = {}
    if v:
        s["rest"] = _lst(facts.unmet_atoms(frame, episode, skip=i))
    else:
        s["done_part"] = _lst(facts.done_atoms(frame, episode, skip=i))
        if "x" in vals:
            s["where"] = facts.where_unless(frame, episode, atom[1], vals["prep"], vals["y"])
    return {k: x for k, x in s.items() if x}


def _moving(frame, atom) -> bool:
    """The object of a put atom is still carried or falling: the atom can be true by position only."""
    return atom[0].lower() in ("on", "in") and len(atom) == 3 and (frame.get("held") == atom[1] or not facts.resting(frame, atom[1]))


def candidates(frame, episode, rng):
    yes = bool(frame["success"]); instr = instruction_text(episode["instruction"])
    alts = yn_alts(yes) + (["Yes, the task has been completed."] if yes else ["No, the task has not been completed yet."])
    t0 = episode.get("goal_truth_t0") or [None] * len(frame["goal"])
    out = []
    if not (yes and any(_moving(frame, a) for a in frame["goal"])):      # 'completed' is not said while the object is in the air
        out = [cand(QTYPE, PROMPTS["task"], {"instr": instr}, "Yes." if yes else "No.", alts, sub="task",
                     predicate={"goal": frame["goal"], "goal_truth": frame["goal_truth"]}, answer_yn="yes" if yes else "no",
                     key="yes" if yes else "no", subtype="task", slots=task_slots(frame, episode, yes), variant="yes" if yes else "no")]
    if len(frame["goal"]) >= 2:
        cnt = noun_counts(frame); names = episode["entities"]
        for i, (atom, v) in enumerate(zip(frame["goal"], frame["goal_truth"])):
            r = atom_values(atom, names, cnt)
            if r is None or v is None or (v and _moving(frame, atom)):
                continue
            if r[0] == "atom_state" and t0[i]:         # already so at the start of the episode: nobody 'opened' or 'turned on' anything
                continue
            out.append(cand(QTYPE, PROMPTS[r[0]], r[1], "Yes." if v else "No.", yn_alts(bool(v)), predicate={"goal_atom": atom, "index": i, "value": bool(v)},
                                 answer_yn="yes" if v else "no", key="yes" if v else "no", subtype="atom", sub=r[0],
                                 slots=atom_slots(frame, episode, atom, i, bool(v), r[1]), variant="yes" if v else "no"))
    return out
