"""Draw the sealed road-photo test set from the OSV-5M test photos already on disk.

Usage: uv run python scripts/seal_road.py [--cap 30] [--seed 2026]
Writes eval/sealed_road.csv and its fingerprint in eval/sealed.json. Refuses to redraw.
"""

import argparse
import json

import pandas as pd

from astrolabe.datasets import ROOT, SEALED
from astrolabe.driving import drives_left
from astrolabe.sealed import fingerprint, pick_road

KEEP = ["id", "latitude", "longitude", "country", "region", "city", "sequence", "creator_username"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=30)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    ds = SEALED["sealed_road"]
    if ds.sample.exists():
        raise SystemExit(f"{ds.sample} already exists; a sealed set is drawn once.")
    have = {p.stem: p for p in (ds.images / "images" / "test").rglob("*.jpg")}
    df = pd.read_csv(ds.images / "test.csv", dtype={"id": str}, usecols=KEEP, keep_default_na=False, na_values=[""])
    df = df[df["id"].isin(have)].dropna(subset=["latitude", "longitude", "country", "sequence"])
    used = pd.read_csv(ROOT / "eval" / "osv5m_sample_2000.csv", dtype={"id": str}, keep_default_na=False)
    out = pick_road(df, used, args.cap, args.seed)[KEEP].copy()
    out["drive_side"] = [int(drives_left(c)) for c in out["country"]]
    out["path"] = [have[i].relative_to(ds.images).as_posix() for i in out["id"]]
    out.to_csv(ds.sample, index=False, lineterminator="\n")

    f = ROOT / "eval" / "sealed.json"
    log = json.loads(f.read_text()) if f.exists() else {}
    n = out["country"].value_counts()
    log[ds.name] = {"photos": len(out), "countries": len(n), "max_per_country": int(n.max()), "seed": args.seed,
                    "sha256": fingerprint(ds.sample), "opened": []}
    f.write_text(json.dumps(log, indent=2) + "\n")
    print(f"{len(out)} photos, {len(n)} countries, median {int(n.median())} per country, {int((n >= args.cap).sum())} at the cap")


if __name__ == "__main__":
    main()
