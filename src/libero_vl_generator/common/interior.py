"""Random interior frames: 2 frames per episode, uniform over the frames that are not within GAP steps of an
already captured frame (t0, grasp / mid, place, final, the first interior frame), seeded by the episode id.

The grasp / place frames are only known while the episode runs, so the capture run renders a few SPARE candidates (a
seeded permutation of 1 .. T-1, greedily spaced from t0, the terminal frame and each other) and, after the run, keeps the
first N_INTERIOR spares (in permutation order) that are > GAP steps from every captured frame. This is the sequential
uniform draw over the valid frames as long as enough spares survive (else fewer interior frames; logged)."""
from __future__ import annotations

import hashlib
import random

N_INTERIOR = 2
GAP = 5            # 'within 5 steps' = |t - c| <= 5
N_SPARES = 6


def order(episode_id: str, T: int) -> list[int]:
    """Seeded permutation of the interior frames 1 .. T-1 (independent of Python's hash seed)."""
    r = random.Random(int(hashlib.sha256(episode_id.encode()).hexdigest()[:16], 16))
    f = list(range(1, T)); r.shuffle(f)
    return f


def far(t: int, others, gap: int = GAP) -> bool:
    return all(abs(t - o) > gap for o in others)


def spares(episode_id: str, T: int, n: int = N_SPARES, gap: int = GAP) -> list[int]:
    """Candidate frames rendered by the capture run, in permutation order."""
    out = []
    for t in order(episode_id, T):
        if far(t, [0, T] + out, gap):
            out.append(t)
            if len(out) == n:
                break
    return out


def choose(spare_frames: list[int], captured: list[int], n: int = N_INTERIOR, gap: int = GAP) -> list[int]:
    """spare_frames in permutation order (only those actually rendered), captured = the non-interior captured frames."""
    out = []
    for t in spare_frames:
        if far(t, list(captured) + out, gap):
            out.append(t)
            if len(out) == n:
                break
    return out
