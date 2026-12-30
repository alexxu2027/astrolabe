"""Our own model for road photos: which photos it learns from, and the groups that keep its scores honest (docs/plan_road.md).

The training photos are the 320 px copies of OSV-5M's training part. `val` and `dev` stay the same photos as for the
everyday model. A training photo within 1 km of one of those is left out, because with many more training photos
the model could otherwise answer `val` from a photo of the same spot.
"""

from __future__ import annotations

import zlib

import numpy as np
import pandas as pd

from .everyday import load_road, split_of
from .trainset import BIG, KM, drop_near_tests

FOLDS = 5


def fold_of(who: str) -> int:
    """Which of the five models never sees this photographer."""
    return zlib.crc32(f"road fold:{who}".encode()) % FOLDS


def km_to(df: pd.DataFrame, spots: pd.DataFrame) -> np.ndarray:
    """Each photo's distance to the nearest of `spots`."""
    from sklearn.neighbors import BallTree

    rad = lambda d: np.radians(d[["latitude", "longitude"]].to_numpy(float))
    return 6371.0 * BallTree(rad(spots), metric="haversine").query(rad(df))[0][:, 0]


def choose(all_photos: pd.DataFrame, held: pd.DataFrame) -> pd.DataFrame:
    """The photos of training photographers that aren't near a held-out photo, plus the held-out photos themselves."""
    train = all_photos[all_photos["split"] == "train"]
    train = train[km_to(train, held) >= KM]
    return pd.concat([train, all_photos[all_photos["id"].isin(held["id"])]]).sort_values("id").reset_index(drop=True)


def load_small() -> pd.DataFrame:
    """The 320 px road photos in the columns of everyday.load_road, with `shard` as well."""
    import duckdb

    d = drop_near_tests(duckdb.sql(f"""
        SELECT id, latitude, longitude, country, creator_username AS who, year(to_timestamp(captured_at / 1000)) AS year,
               'train320/' || path AS file, shard
        FROM read_parquet('{(BIG / "manifest").as_posix()}/*.parquet') ORDER BY id
    """).df())
    d = d.assign(split=d["who"].map(split_of), kind="road")
    big = load_road()
    return choose(d, big[big["split"] != "train"])
