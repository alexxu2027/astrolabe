"""Choosing training photos from OSV-5M's training half.

The pick is balanced by country and decided from the labels alone, so it can
be rebuilt exactly from the seed, the list of shards and the cap.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import pandas as pd

# Big files live outside the repo. Set ASTROLABE_BIG to use another drive.
BIG = Path(os.environ.get("ASTROLABE_BIG", "M:/astrolabe"))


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
