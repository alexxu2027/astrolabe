"""Is the tool as sure as it should be, and when should it say "not sure"?

Fit on tune photos, check on test photos. Nothing here looks at sealed sets.
"""

from __future__ import annotations

import numpy as np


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


def _inputs(conf, road_like) -> np.ndarray:
    p = np.clip(np.asarray(conf, float), 1e-4, 1 - 1e-4)
    return np.column_stack([np.log(p / (1 - p)), np.broadcast_to(np.asarray(road_like, float), p.shape)])


def fit_confidence(conf, road_like, ok, weights=None) -> dict:
    """A smooth curve (logistic regression) from the map's confidence to how often it is really right.

    How road-like the photo looks is an input too, because the map can be too
    sure on one kind of photo and not the other. Three numbers are fitted.
    """
    from sklearn.linear_model import LogisticRegression

    m = LogisticRegression().fit(_inputs(conf, road_like), np.asarray(ok, bool), sample_weight=weights)
    if m.coef_[0, 0] <= 0:
        raise ValueError("surer answers are not right more often; the confidence can't be used")
    return {"intercept": float(m.intercept_[0]), "confidence": float(m.coef_[0, 0]), "road_like": float(m.coef_[0, 1])}


def corrected(conf, road_like, model: dict) -> np.ndarray:
    """The map's confidence, corrected so that "80%" is right about 80% of the time."""
    return sigmoid(model["intercept"] + _inputs(conf, road_like) @ [model["confidence"], model["road_like"]])
