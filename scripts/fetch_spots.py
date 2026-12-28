"""The photos for docs/plan_spots.md: everyday photos taken on shop streets, by people none of our models has seen.

From the YFCC list already on M: (no Flickr request is made): photos in a patch of about 100 m with at least 10 listed
places, by nobody in our training, practice or Im2GPS3k photos, at most two per person and at least 1 km apart. A fixed
hash of the person decides who is practice and who is test. Fetched, blurred and saved exactly like the training photos
(scripts/fetch_yfcc.py), to M:/astrolabe/spots. Can be stopped and started again.

Read them with: Shards("practice", home=SPOTS) or, once and at the end, Shards("test", home=SPOTS)

Usage: python scripts/fetch_spots.py choose | fetch
"""

import argparse
import sys
import zlib

import duckdb
import fetch_yfcc as archive
import numpy as np
import pandas as pd

from astrolabe import yfcc
from astrolabe.geo import haversine_km
from astrolabe.names import LIST
from astrolabe.trainset import BIG

SPOTS = BIG / "spots"
CHOSEN = SPOTS / "chosen.parquet"
SHOPS, PER_PERSON, APART_KM = 10, 2, 1.0
SHARD, SEED = 2_000, 20261228


def half_of(uid: str) -> str:
    return ("practice", "test")[zlib.crc32(f"spots:{uid}".encode()) % 2]


def choose() -> None:
    if CHOSEN.exists():
        return
    import h3

    from astrolabe.borders import Borders
    con = duckdb.connect()
    con.register("tests", pd.DataFrame({"uid": sorted(archive.test_people())}))
    d = con.sql(f"""
        WITH busy AS (
            SELECT floor(lat * 1000) a, floor(lon * 1000) b FROM read_parquet('{(LIST / "names.parquet").as_posix()}')
            WHERE source = 'place' GROUP BY 1, 2 HAVING count(DISTINCT (lat, lon)) >= {SHOPS})
        SELECT e.* FROM read_parquet('{archive.ELIGIBLE.as_posix()}') e
        JOIN busy ON floor(e.lat * 1000) = a AND floor(e.lon * 1000) = b
        WHERE uid NOT IN (SELECT uid FROM read_parquet('{archive.CHOSEN.as_posix()}')) AND uid NOT IN (SELECT uid FROM tests)
        ORDER BY id""").df()
    print(f"{len(d):,} photos by {d['uid'].nunique():,} people")
    d = d[yfcc.real_spot(d["lat"], d["lon"])].sample(frac=1.0, random_state=SEED)
    keep = []
    for _, g in d.groupby("uid", sort=False):
        got = [0]
        for k in range(1, len(g)):
            if len(got) == PER_PERSON:
                break
            if haversine_km(g["lat"].iat[k], g["lon"].iat[k], g["lat"].to_numpy()[got], g["lon"].to_numpy()[got]).min() >= APART_KM:
                got.append(k)
        keep.append(g.iloc[got])
    d = pd.concat(keep)
    when = pd.to_datetime(d["taken_text"], errors="coerce", format="%Y-%m-%d %H:%M:%S.%f")
    d["year"] = when.dt.year.where(when.dt.year <= 2014).astype("Int16")
    d["cell"] = [h3.latlng_to_cell(a, b, 3) for a, b in zip(d["lat"], d["lon"])]
    d["country"] = Borders().country_of(d["lat"].to_numpy(), d["lon"].to_numpy(), max_sea_km=20)
    d["split"] = d["uid"].map(half_of)
    d = d[d["country"] != ""].sample(frac=1.0, random_state=SEED).sort_values("split", kind="stable").reset_index(drop=True)
    d["shard"] = np.where(d["split"] == "practice", 0, 100) + d.groupby("split").cumcount() // SHARD  # halves never share a file
    SPOTS.mkdir(exist_ok=True)
    archive.write_parquet(d.drop(columns="taken_text"), CHOSEN)
    print(d.groupby("split").agg(photos=("id", "size"), people=("uid", "nunique")), d["country"].value_counts().head(8).to_dict())


def fetch(args) -> None:
    archive.HOME, archive.SHARDS, archive.CHOSEN = SPOTS, SPOTS / "shards", CHOSEN
    archive.READY = "Photos of docs/plan_spots.md. The shards from 100 on are the test half: read them once, at the end.\n"
    archive.fetch(args)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["choose", "fetch"])
    a = ap.parse_args()
    if a.step == "choose":
        sys.exit(choose())
    a.workers, a.downloads, a.shards = 4, 16, None
    fetch(a)
