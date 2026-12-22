"""Which half of a test set a photo is in: "tune" (settings are chosen on it) or "test" (scores come from it).

Whole photographers go to one half. People photograph the same places with the
same camera, so splitting by photo (as we did until 2026-12-22) left 68% of the
road test half and 96% of the everyday one sharing a photographer with the tune half.
"""

from __future__ import annotations

import zlib

import numpy as np
import pandas as pd


def photographers(sample: pd.DataFrame) -> pd.Series:
    """Who took each photo: a column if the list has one, else the owner in a Flickr file name."""
    for col in ("creator_username", "user"):
        if col in sample:
            who = sample[col].astype(str)
            break
    else:
        who = sample["path"].astype(str).str.extract(r"_([^_]+@N\d+)\.", expand=False)
    if who.isna().any() or (who == "").any():
        raise ValueError("some photos have no photographer")
    return who


def tune_mask(sample: pd.DataFrame) -> np.ndarray:
    """True for tune photos. Needs the whole sample: the split depends on every photo in it.

    The most active photographers are placed first, each in the half with fewer
    photos so far; a fixed hash orders the rest. It never looks at a score.
    """
    who = photographers(sample)
    n = who.value_counts()
    order = sorted(n.index, key=lambda u: (-n[u], zlib.crc32(u.encode()), u))
    size, tune = [0, 0], {}
    for u in order:
        tune[u] = size[0] <= size[1]
        size[0 if tune[u] else 1] += int(n[u])
    return who.map(tune).to_numpy(bool)
