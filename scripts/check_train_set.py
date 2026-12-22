"""Stop before training if a training photo is also a road test photo, or was taken too close to one.

Checks every training photo against all road test sets, the sealed ones
included (positions and ids only; no photo is opened). Exits with an error on
any shared photo, shared drive, or distance under 1 km.

Usage: uv run python scripts/check_train_set.py
"""

import duckdb
import numpy as np
import pandas as pd
from sklearn.neighbors import BallTree

from astrolabe.datasets import ROOT
from astrolabe.trainset import BIG

KM = 1.0


def main() -> None:
    train = duckdb.sql(f"""SELECT id, sequence, latitude, longitude, country, path
                           FROM read_parquet('{(BIG / "manifest" / "*.parquet").as_posix()}')""").df()
    assert train["id"].is_unique, "a training photo appears twice"
    tree = BallTree(np.radians(train[["latitude", "longitude"]].to_numpy(float)), metric="haversine")
    bad = 0
    for f in ("osv5m_sample_2000", "sealed_road", "sealed_unseen"):
        t = pd.read_csv(ROOT / "eval" / f"{f}.csv", dtype={"id": str}, keep_default_na=False)
        km = 6371.0 * tree.query(np.radians(t[["latitude", "longitude"]].to_numpy(float)))[0][:, 0]
        same, drives, near = t["id"].isin(train["id"]).sum(), t["sequence"].isin(train["sequence"]).sum(), int((km < KM).sum())
        bad += same + drives + near
        print(f"{f}: {len(t):,} photos; shared photos {same}, shared drives {drives}, nearer than {KM:.0f} km {near}; "
              f"nearest {km.min():.2f} km, median {np.median(km):.1f} km")
    missing = [p for p in train["path"].sample(2000, random_state=0) if not (BIG / "train320" / p).exists()]
    print(f"{len(train):,} training photos, {train['country'].nunique()} countries; {len(missing)} files missing of 2,000 looked for")
    if bad or missing:
        raise SystemExit("Not safe to train on.")


if __name__ == "__main__":
    main()
