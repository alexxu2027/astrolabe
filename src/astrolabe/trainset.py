"""Choosing training photos from OSV-5M's training half.

The pick is balanced by country and decided from the labels alone, so it can
be rebuilt exactly from the seed, the list of shards and the cap.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

# Big files live outside the repo. Set ASTROLABE_BIG to use another drive.
BIG = Path(os.environ.get("ASTROLABE_BIG", "M:/astrolabe"))


ROAD_TESTS = ("osv5m_sample_2000", "sealed_road", "sealed_unseen")
KM = 1.0  # no training photo may be nearer than this to a road test photo


def km_to_tests(df: pd.DataFrame, tests: tuple[str, ...] = ROAD_TESTS) -> np.ndarray:
    """Each photo's distance to the nearest road test photo. Uses the test lists' positions only."""
    from sklearn.neighbors import BallTree

    from .datasets import ROOT

    spots = pd.concat([pd.read_csv(ROOT / "eval" / f"{t}.csv", usecols=["latitude", "longitude"]) for t in tests])
    tree = BallTree(np.radians(spots[["latitude", "longitude"]].to_numpy(float)), metric="haversine")
    return 6371.0 * tree.query(np.radians(df[["latitude", "longitude"]].to_numpy(float)))[0][:, 0]


def drop_near_tests(df: pd.DataFrame) -> pd.DataFrame:
    return df[km_to_tests(df) >= KM].reset_index(drop=True)


def pick(labels: pd.DataFrame, cap: int, n_shards: int, seed: int) -> pd.DataFrame:
    """The photos to keep from one shard.

    One photo per drive (Mapillary sequence) within the shard; the same drive can
    turn up again in another shard. Then at most cap / n_shards per
    country, so a country's photos are spread over the shards and no country
    passes `cap` by more than rounding.
    """
    df = labels.sort_values("id").sample(frac=1.0, random_state=seed)
    df = df.drop_duplicates("sequence")
    quota = math.ceil(cap / n_shards)
    return df[df.groupby("country").cumcount() < quota].sort_values("id")
