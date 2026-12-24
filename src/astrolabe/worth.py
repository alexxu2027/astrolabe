"""Is a new source worth adding? A quick answer on the tune halves, before anything touches a test half.

The map we have now is one source and the new one another. Two weights are fitted without the
photo's photographer and compared with the present map alone, whose weight is fitted the same
way, so a gain can't come from merely sharpening it. Any photo outside the tune halves is refused.

    from astrolabe.worth import worth
    worth({"im2gps3k": {photo_id: HexMap or None, ...}, "osv5m": {...}}, tries=1)
"""

from __future__ import annotations

import pickle

import h3
import numpy as np

from .datasets import BLURRED
from .fusion import Pool, Stack, compact, stack
from .hexmap import HexMap
from .keep import gain

FOLDS = 5
BAR, HARM = 0.04, 0.01  # docs/plan_everyday.md
CACHE = BLURRED / "worth"


def load(ds: str) -> dict:
    """The tune photos of a set with today's fused maps: ids, lat, lon, country, photographer, maps, base, cells.

    Written by scripts/worth_maps.py. `base` and `cells` (each country's hexagons) are for building new maps.
    """
    with open(CACHE / f"{ds}.pkl", "rb") as f:  # our own file, never downloaded
        return pickle.load(f)


def folds(who, k: int = FOLDS) -> np.ndarray:
    names, idx = np.unique(np.asarray(who), return_inverse=True)
    return (np.random.default_rng(0).permutation(len(names)) % k)[idx]


def _pool(stacks: list, pick) -> Pool:
    return Pool([Stack(cells=None, tiers=None, logp=stacks[i][0], counts=stacks[i][1], base=None) for i in pick],
                [stacks[i][2] for i in pick])


def compare(maps_now: list[HexMap], maps_new: list[HexMap | None], lats, lons, who) -> tuple[np.ndarray, np.ndarray, list]:
    """Per photo: the log score with today's map alone and with the new source, and the weights of each fold."""
    stacks = []
    for now, new, lat, lon in zip(maps_now, maps_new, lats, lons, strict=True):
        if new is not None:
            new = HexMap(res=new.res, cells=new.cells, probs=new.probs, background=new.background, base=now.base)
        st = stack([now, new])
        stacks.append(compact(st.logp, st.counts, st.row_of(h3.latlng_to_cell(lat, lon, now.res))))
    fold, before, after, weights = folds(who), np.empty(len(stacks)), np.empty(len(stacks)), []
    for k in range(FOLDS):
        fit, out = _pool(stacks, np.flatnonzero(fold != k)), np.flatnonzero(fold == k)
        a, b = fit.fit(mask=[True, False]), fit.fit()
        held = _pool(stacks, out)
        before[out], after[out] = held.log_scores(a), held.log_scores(b)
        weights.append([float(a[0]), *map(float, b)])
    return before, after, weights


def verdict(target: dict, other: dict) -> bool:
    return target["gain"] >= BAR and target["low"] > 0 and other["low"] >= -HARM


def worth(new: dict[str, dict[str, HexMap | None]], tries: int = 1, target: str = "im2gps3k") -> dict:
    """The gain on each set given, and whether the source passes (only if both sets are given)."""
    out = {}
    for ds, maps in new.items():
        d = load(ds)
        if set(maps) != set(d["ids"]):
            raise ValueError(f"{ds}: give a map, or None, for every tune photo and for no other photo")
        before, after, w = compare(d["maps"], [maps[i] for i in d["ids"]], d["lat"], d["lon"], d["photographer"])
        out[ds] = gain(before, after, d["country"], d["photographer"], tries) | {"weights_alone_now_new": w}
    if len(out) == 2:
        out["passes"] = verdict(out[target], next(v for k, v in out.items() if k != target))
    return out
