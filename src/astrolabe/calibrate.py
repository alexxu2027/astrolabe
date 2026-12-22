"""Is the tool as sure as it should be, and when should it say "not sure"?

Fit on tune photos, check on test photos. Nothing here looks at sealed sets.
"""

from __future__ import annotations

import numpy as np

Z95 = 1.96


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, float)))


def fit_temperature(logits, y, weights=None) -> float:
    """The number to divide logits by so that "80% sure" is right 80% of the time (lowest log loss)."""
    from scipy.optimize import minimize_scalar

    s, y = np.asarray(logits, float), np.asarray(y, float)
    w = np.ones(len(s)) if weights is None else np.asarray(weights, float)
    w = w / w.sum()

    def loss(log_t):
        z = s / np.exp(log_t)
        return float(w @ (np.logaddexp(0, z) - y * z))

    return float(np.exp(minimize_scalar(loss, bounds=(-4, 4), method="bounded").x))


def reliability(conf, ok, edges=(0, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0)) -> list[dict]:
    """Per confidence band: how sure the tool was on average, and how often it was right."""
    conf, ok = np.asarray(conf, float), np.asarray(ok, bool)
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf >= lo) & ((conf < hi) | (hi == edges[-1]))
        if m.any():
            out.append({"from": lo, "to": hi, "photos": int(m.sum()), "said": float(conf[m].mean()),
                        "right": float(ok[m].mean())})
    return out


def calibration_gap(conf, ok, **kw) -> float:
    """Average distance between "how sure" and "how often right", over photos (0 is perfect)."""
    r = reliability(conf, ok, **kw)
    return sum(b["photos"] * abs(b["said"] - b["right"]) for b in r) / sum(b["photos"] for b in r)


def low_end(right: int, n: int) -> float:
    """Low end of the 95% range for a share (Wilson)."""
    if n == 0:
        return 0.0
    p, z2 = right / n, Z95**2
    return (p + z2 / (2 * n) - Z95 * np.sqrt(p * (1 - p) / n + z2 / (4 * n * n))) / (1 + z2 / n)


def threshold_for(conf, ok, target: float, min_photos: int = 50) -> float | None:
    """The lowest confidence above which answers are right at least `target` of the time.

    Uses the low end of the range, so a lucky handful of photos can't set the
    bar, and needs every higher bar with enough photos to pass too. None if no bar does.
    """
    order = np.argsort(-np.asarray(conf, float), kind="stable")
    c, o = np.asarray(conf, float)[order], np.asarray(ok, bool)[order]
    right, best = np.cumsum(o), None
    for i in range(min_photos - 1, len(c)):
        if i + 1 < len(c) and c[i + 1] == c[i]:
            continue  # a bar can't split equal confidences
        if low_end(int(right[i]), i + 1) < target:
            break
        best = float(c[i])
    return best
