"""Build the static heatmap page: site/index.html reads site/data.js.

Picks a fixed gallery of test-half images (one per country, so the page is
not all Europe), builds each prior's map with the settings chosen by
scripts/score_maps.py, and writes the most likely cells (up to 90% of the
probability, at most --max-cells) as hexagon outlines with their probabilities.

Photos are copied as small thumbnails to site/img/, which is committed so the
page works for anyone (Alex agreed 2026-12-10). OSV-5M photos are CC-BY-SA 4.0:
the page credits each photographer, and site/img/README.md states the license.

Open site/index.html in a browser; no server needed.

Usage: uv run python scripts/make_site.py [--n 24] [--seed 7]
"""

import argparse
import json
from pathlib import Path

import h3
import numpy as np
import pandas as pd
from PIL import Image

from astrolabe.countries import country_name
from astrolabe.geo import haversine_km
from astrolabe.hexmap import cell_area_km2, from_points, num_cells

ROOT = Path(__file__).resolve().parents[1]
OSV = ROOT / "data" / "osv5m"
CAND = ROOT / "data" / "candidates"
SITE = ROOT / "site"
PRIORS = ["plonk", "osv5m_baseline", "geoclip"]
LABELS = {"plonk": "PLONK", "osv5m_baseline": "OSV-5M baseline", "geoclip": "GeoCLIP"}


def ring(cell: str) -> list[list[float]]:
    """Cell outline as [lat, lon] pairs, with longitudes kept continuous across the date line."""
    pts = [list(p) for p in h3.cell_to_boundary(cell)]
    for i in range(1, len(pts)):
        while pts[i][1] - pts[i - 1][1] > 180:
            pts[i][1] -= 360
        while pts[i][1] - pts[i - 1][1] < -180:
            pts[i][1] += 360
    return [[round(a, 4), round(b, 4)] for a, b in pts]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-cells", type=int, default=400)
    ap.add_argument("--sample", default="eval/osv5m_sample_2000.csv")
    args = ap.parse_args()

    settings = json.loads((ROOT / "results" / "map_settings.json").read_text())
    metrics = json.loads((ROOT / "results" / "maps_metrics.json").read_text())
    res = settings["res"]
    sample = pd.read_csv(ROOT / args.sample, dtype={"id": str})
    test = sample[sample["id"].map(lambda i: int(i) % 2 == 1)]
    picks = (test.sample(frac=1.0, random_state=args.seed).drop_duplicates("country")
             .head(args.n).sort_values("country"))

    cands = {}
    for p in PRIORS:
        d = np.load(CAND / f"{p}.npz")
        idx = {str(i): k for k, i in enumerate(d["ids"])}
        cands[p] = (idx, d["lats"], d["lons"], d["weights"])

    (SITE / "img").mkdir(parents=True, exist_ok=True)
    n_total = num_cells(res)
    items = []
    for _, r in picks.iterrows():
        with Image.open(OSV / r["path"]) as im:
            im = im.convert("RGB")
            im.thumbnail((640, 640))
            im.save(SITE / "img" / f"{r['id']}.jpg", quality=80)
        item = {"id": r["id"], "country": country_name(r["country"]), "lat": round(r["latitude"], 4),
                "lon": round(r["longitude"], 4), "credit": str(r["creator_username"]), "maps": {}}
        for p in PRIORS:
            idx, la, lo, w = cands[p]
            k = idx[r["id"]]
            s = settings[p]
            m = from_points(la[k], lo[k], w[k], res=res, bandwidth_km=s["bandwidth_km"],
                            background=s["background"])
            total = m.probs + m.per_cell_background
            keep = min(args.max_cells, int(np.searchsorted(np.cumsum(total), 0.9)) + 1, len(m.cells))
            blat, blon = m.top
            area90, _ = m.region(0.9)
            item["maps"][p] = {
                "cells": [{"ring": ring(str(c)), "p": float(f"{pr:.4g}")} for c, pr in zip(m.cells[:keep], total[:keep])],
                "shown_mass": round(float(total[:keep].sum()), 3),
                "best": [round(blat, 4), round(blon, 4)],
                "best_miss_km": round(float(haversine_km(r["latitude"], r["longitude"], blat, blon))),
                "times_blind": round(m.prob_at(r["latitude"], r["longitude"]) * n_total, 1),
                "rank": m.rank_of(r["latitude"], r["longitude"]),
                "in90": m.contains(r["latitude"], r["longitude"], 0.9),
                "area90_km2": round(area90 * cell_area_km2(res)),
            }
        items.append(item)

    summary = [{"prior": p, "label": LABELS[p], **{k: metrics[p]["test"][k] for k in
                ("times_blind", "top1", "top10", "cover50", "cover90", "area50_km2", "area90_km2",
                 "best_cell_median_miss_km", "bandwidth_km", "background", "n_test")}}
               for p in PRIORS if p in metrics]
    data = {"res": res, "cell_km2": round(cell_area_km2(res)), "n_cells": n_total,
            "priors": [{"id": p, "label": LABELS[p]} for p in PRIORS], "summary": summary, "items": items}
    (SITE / "data.js").write_text("window.ASTROLABE = " + json.dumps(data, separators=(",", ":")) + ";\n",
                                  encoding="utf-8")
    size = (SITE / "data.js").stat().st_size / 1e6
    print(f"wrote site/data.js ({size:.1f} MB), {len(items)} images, thumbnails in site/img/")


if __name__ == "__main__":
    main()
