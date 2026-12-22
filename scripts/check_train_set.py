"""Stop before training if a training photo is also a road test photo, or was taken too close to one.

Checks every training photo against all road test sets, the sealed ones
included (positions and ids only; no photo is opened). Exits with an error on
any shared photo, shared drive, or distance under 1 km.

Usage: uv run python scripts/check_train_set.py
"""

import duckdb
import pandas as pd

from astrolabe.datasets import ROOT
from astrolabe.driveside import load_manifest
from astrolabe.trainset import BIG, KM, ROAD_TESTS, km_to_tests


def main() -> None:
    folder = BIG / "manifest"
    train = load_manifest(folder)  # what training really uses: photos too close to a test photo are already dropped
    everything = duckdb.sql(f"SELECT id, sequence FROM read_parquet('{(folder / '*.parquet').as_posix()}')").df()
    assert everything["id"].is_unique, "a training photo appears twice"
    train = train.merge(everything, on="id", validate="one_to_one")
    bad = 0
    for f in ROAD_TESTS:
        t = pd.read_csv(ROOT / "eval" / f"{f}.csv", dtype={"id": str}, keep_default_na=False)
        km = km_to_tests(train, (f,))
        same, drives, near = t["id"].isin(train["id"]).sum(), t["sequence"].isin(train["sequence"]).sum(), int((km < KM).sum())
        bad += same + drives + near
        print(f"{f}: {len(t):,} photos; shared photos {same}, shared drives {drives}, training photos nearer than {KM:.0f} km {near}; "
              f"nearest {km.min():.2f} km")
    missing = [p for p in train["path"].sample(2000, random_state=0) if not (BIG / "train320" / p).exists()]
    print(f"{len(train):,} training photos, {train['country'].nunique()} countries, {len(everything) - len(train)} dropped as too close; "
          f"{len(missing)} files missing of 2,000 looked for")
    if bad or missing:
        raise SystemExit("Not safe to train on.")


if __name__ == "__main__":
    main()
