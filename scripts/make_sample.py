"""Draw the fixed, country-balanced evaluation sample from the downloaded OSV-5M shard.

Balancing: every country contributes one image per "round" until the sample is
full, so small countries are not drowned out by the US and Europe. Only one
image per Mapillary sequence is used, to avoid near-duplicate frames.

Output: eval/osv5m_sample_<n>.csv (IDs, true coordinates, labels and the
Mapillary creator for CC-BY-SA attribution). The images themselves stay in data/.

Usage: uv run python scripts/make_sample.py [--n 2000] [--seed 42]
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OSV = ROOT / "data" / "osv5m"
KEEP = ["id", "latitude", "longitude", "country", "region", "city", "drive_side", "sequence", "creator_username"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    have = {p.stem: p for p in (OSV / "images" / "test").rglob("*.jpg")}
    print(f"images on disk: {len(have):,}")

    df = pd.read_csv(OSV / "test.csv", dtype={"id": str}, usecols=KEEP)
    df = df[df["id"].isin(have.keys())].dropna(subset=["latitude", "longitude", "country"])
    print(f"labelled images in shard: {len(df):,} across {df['country'].nunique()} countries")

    rng = np.random.default_rng(args.seed)
    df = df.sample(frac=1.0, random_state=args.seed)  # seeded shuffle
    df = df.drop_duplicates("sequence")  # one frame per sequence
    df["round"] = df.groupby("country").cumcount()  # 0, 1, 2 ... within each country
    df["tiebreak"] = rng.random(len(df))  # who gets the last partial round
    sample = df.sort_values(["round", "tiebreak"]).head(args.n)

    sample = sample.drop(columns=["round", "tiebreak"]).sort_values("id")
    sample["path"] = [have[i].relative_to(OSV).as_posix() for i in sample["id"]]

    out = ROOT / "eval" / f"osv5m_sample_{args.n}.csv"
    out.parent.mkdir(exist_ok=True)
    sample.to_csv(out, index=False)

    counts = sample["country"].value_counts()
    print(f"wrote {len(sample):,} rows to {out.relative_to(ROOT)}")
    print(f"countries: {len(counts)}; images per country: min {counts.min()}, median {int(counts.median())}, max {counts.max()}")


if __name__ == "__main__":
    main()
