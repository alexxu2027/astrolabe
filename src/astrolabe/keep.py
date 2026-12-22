"""Does a new clue earn its place? The rule in docs/clue_rule.md, as code.

Written before any trained clue was fused, so the bar can't be moved to fit a
result. Scores are per photo: the log of the probability the fused map gives
the true place, with the clue and without it.
"""

from __future__ import annotations

import numpy as np

MIN_GAIN = 0.02  # mean log score: the true place gets about 2% more probability on a typical (geometric mean) photo
MAX_LOSS = 0.01  # on the kind of photo the clue isn't meant for
DRAWS = 10_000


def gain(before, after, countries, tries: int = 1, seed: int = 0) -> dict:
    """Mean gain, and its range when whole countries are redrawn.

    Photos from one country tend to gain or lose together, so redrawing single
    photos would make the range too narrow. The range is 95% for a clue's first
    version and widens with each further version tried (Bonferroni).
    """
    d = np.asarray(after, float) - np.asarray(before, float)
    if not np.isfinite(d).all():
        raise ValueError("scores must be finite")
    _, idx = np.unique(np.asarray(countries), return_inverse=True)
    total, n = np.bincount(idx, weights=d), np.bincount(idx)
    draw = np.random.default_rng(seed).integers(len(n), size=(DRAWS, len(n)))
    means = total[draw].sum(1) / n[draw].sum(1)
    a = 0.05 / tries / 2
    return {"gain": float(d.mean()), "low": float(np.quantile(means, a)), "high": float(np.quantile(means, 1 - a)),
            "photos": len(d), "countries": len(n), "tries": tries}


def keep(target: dict, other: dict) -> tuple[bool, list[str]]:
    """Whether the clue stays, and every reason it doesn't. `target` is the kind of photo it is meant for."""
    why = []
    if target["gain"] < MIN_GAIN:
        why.append(f"gain {target['gain']:+.3f} is under {MIN_GAIN}")
    if target["low"] <= 0:
        why.append(f"the gain could be chance (range {target['low']:+.3f} to {target['high']:+.3f})")
    if other["low"] < -MAX_LOSS:
        why.append(f"it may cost the other photos more than {MAX_LOSS} (range goes down to {other['low']:+.3f})")
    return not why, why
