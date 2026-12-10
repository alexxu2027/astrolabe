"""Download Natural Earth country borders and build the files astrolabe.borders reads.

1. data/natural_earth/ne_10m_admin_0_countries.geojson (Natural Earth, public domain)
2. data/natural_earth/countries.geojson: one land piece per feature, with
   OSV-5M-style codes (territories such as Reunion split from their parent)
3. data/natural_earth/cells_res3.json: country -> overlapping H3 res-3 cells

Then it checks the borders against the labels we already trust: the share
of the OSV-5M evaluation sample whose border-based country equals its label.

Usage: uv run python scripts/build_borders.py
"""

import urllib.request
from pathlib import Path

import pandas as pd

from astrolabe.borders import NE_DIR, NE_RAW, Borders, build

ROOT = Path(__file__).resolve().parents[1]
URL = ("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/"
       "master/geojson/ne_10m_admin_0_countries.geojson")


def main() -> None:
    NE_DIR.mkdir(parents=True, exist_ok=True)
    if not NE_RAW.exists():
        urllib.request.urlretrieve(URL, NE_RAW)
    changes = build(ROOT / "data" / "osv5m" / "test.csv")
    print("land pieces relabelled from OSV-5M labels:", changes)

    b = Borders()
    cells = b.cells(3)
    land = set().union(*cells.values())
    print(f"{len(cells)} countries; {len(land):,} land cells at res 3 (of 41,162)")

    s = pd.read_csv(ROOT / "eval" / "osv5m_sample_2000.csv")
    got = b.country_of(s["latitude"], s["longitude"])
    ok = got == s["country"].to_numpy()
    print(f"OSV-5M sample: border country matches the label for {ok.mean():.1%} of {len(s)} photos")
    bad = s.loc[~ok, "country"].to_numpy() + "->" + got[~ok]
    print("mismatches (label->border):", pd.Series(bad).value_counts().head(15).to_dict())


if __name__ == "__main__":
    main()
