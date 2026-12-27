"""One module per VL question type. Each exposes QTYPE, STATUS ('main' | 'minor' = small share | 'pool_only' = not in sample sets), PROMPT (or
PROMPTS per sub-pool: the canonical wording = prompts/<qtype>.json train[0]), optional EGO = True (needs the wrist image:
two-image formats only) and candidates(frame, episode, rng) -> list[Candidate]. Modules are pure Python over the frame
record written by render.sim_replay.snapshot (no simulator). Registry order = catalogue order of docs/question_types.md."""
from . import (ground1, ground1_alt, groundN, relation, yn_exist, yn_pred, yn_left, caption, task_progress,
               ground_gripper, ground1_ego, yn_exist_ego, both_views)

REGISTRY = {m.QTYPE: m for m in (ground1, relation, yn_pred, task_progress, groundN, caption, ground_gripper, ground1_ego, yn_exist_ego,
                                 both_views, yn_exist, yn_left, ground1_alt)}
EGO_TYPES = frozenset(t for t, m in REGISTRY.items() if getattr(m, "EGO", False))
