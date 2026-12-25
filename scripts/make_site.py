"""Build the static heatmap page: site/index.html reads site/data.js.

Picks a fixed gallery of test-half road photos (one per country, so the page
is not all Europe). For each it builds every source's map exactly as
scripts/fuse.py scored them (astrolabe.sources, land background), the fused
map with the saved weights and road-photo switch (results/fusion_model.json),
and a plain-English "why" line (astrolabe.why). Each view shows the most
likely hexagons (up to 90% of the probability, at most --max-cells).

Only OSV-5M road photos appear: the everyday test photos (Im2GPS3k, Flickr)
are not ours to publish. Photos are copied as small thumbnails to site/img/,
which is committed so the page works for anyone (Alex agreed 2026-12-10).
OSV-5M photos are CC-BY-SA 4.0: the page credits each photographer, and
site/img/README.md states the license.

Open site/index.html in a browser; no server needed. GitHub Pages stays off
until Alex says so.

Usage: uv run python scripts/make_site.py [--n 24] [--seed 7]
"""

import argparse
import json
from pathlib import Path

import h3
import numpy as np
import pandas as pd

from astrolabe.borders import Borders
from astrolabe.countries import CountryLookup, country_name
from astrolabe.datasets import CACHE, Photos, get
from astrolabe.datasets import CANDIDATES as CAND
from astrolabe.fusion import CountryTable, FusionModel, fuse, stack, zero_shot_feature
from astrolabe.geo import haversine_km
from astrolabe.halves import tune_mask
from astrolabe.hexmap import Base, cell_area_km2, num_cells
from astrolabe.sources import (
    EVERYDAY_PROMPTS,
    MAP_SOURCES,
    ROAD_PROMPTS,
    SOURCES,
    add_trained_clues,
    describe_text,
    load_text_clues,
    source_maps,
    streetclip_clue,
)
from astrolabe.sources import LABELS as SOURCE_LABELS
from astrolabe.views import whole_inputs
from astrolabe.why import explain_photo

ROOT = Path(__file__).resolve().parents[1]
OSV = ROOT / "data" / "osv5m"
SITE = ROOT / "site"
RESULTS = ROOT / "results"
VIEWS = ["fused", "plonk", "osv5m_baseline", "geoclip", "plonk_yfcc"]
LABELS = {"fused": "All combined", "plonk": "PLONK (road)", "osv5m_baseline": "OSV-5M baseline",
          "geoclip": "GeoCLIP", "plonk_yfcc": "PLONK (Flickr)"}


def ring(cell: str) -> list[list[float]]:
    """Cell outline as [lat, lon] pairs, with longitudes kept continuous across the date line."""
    pts = [list(p) for p in h3.cell_to_boundary(cell)]
    for i in range(1, len(pts)):
        while pts[i][1] - pts[i - 1][1] > 180:
            pts[i][1] -= 360
        while pts[i][1] - pts[i - 1][1] < -180:
            pts[i][1] += 360
    return [[round(a, 4), round(b, 4)] for a, b in pts]


def view(m, tlat, tlon, max_cells: int) -> dict:
    total = m.totals
    keep = min(max_cells, int(np.searchsorted(np.cumsum(total), 0.9)) + 1, len(m.cells))
    blat, blon = m.top
    area90, _ = m.region(0.9)
    return {
        "cells": [{"ring": ring(str(c)), "p": float(f"{pr:.4g}")} for c, pr in zip(m.cells[:keep], total[:keep])],
        "best": [round(blat, 4), round(blon, 4)],
        "best_miss_km": round(float(haversine_km(tlat, tlon, blat, blon))),
        "times_blind": round(m.prob_at(tlat, tlon) * num_cells(m.res), 1),
        "rank": m.rank_of(tlat, tlon),
        "in90": m.contains(tlat, tlon, 0.9),
        "area90_km2": round(area90 * cell_area_km2(m.res)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-cells", type=int, default=400)
    ap.add_argument("--sample", default="eval/osv5m_sample_2000.csv")
    args = ap.parse_args()

    model = FusionModel.load(RESULTS / "fusion_model.json")
    if model.sources != SOURCES:
        raise SystemExit("results/fusion_model.json was made with other sources. Run scripts/fuse.py first.")
    f = RESULTS / "confidence.json"
    if not f.exists():
        raise SystemExit("Run scripts/confidence.py first.")
    confidence = json.loads(f.read_text(encoding="utf-8"))
    correction = confidence["model"]
    words = {d: {w: r[w] for w in ("confident", "fairly sure", "unsure")} for d, r in confidence["test"].items()}
    metrics = json.loads((RESULTS / "fusion_metrics.json").read_text(encoding="utf-8"))
    res = model.raw["res"]
    borders = Borders()
    country_cells = borders.cells(res)
    base = Base(res, frozenset().union(*country_cells.values()), sea_share=model.raw["sea_share"])
    table = CountryTable(country_cells)

    sample = pd.read_csv(ROOT / args.sample, dtype={"id": str})
    test = sample[~tune_mask(sample)]
    picks = (test.sample(frac=1.0, random_state=args.seed).drop_duplicates("country")
             .head(args.n).sort_values("country"))
    ids = list(picks["id"])

    cands = {}
    for p in MAP_SOURCES:
        d = dict(np.load(CAND / f"{p}.npz", allow_pickle=False))
        idx = {str(i): k for k, i in enumerate(d["ids"])}
        cands[p] = (idx, d["lats"], d["lons"], d["weights"])

    # StreetCLIP: country guesses and the road-photo switch, from the cached image embeddings.
    from astrolabe.priors.streetclip_prior import StreetCLIPPrior
    prior = StreetCLIPPrior(CountryLookup(OSV / "test.csv", exclude_ids=sample["id"]))
    prior.encoder.load_cache(CACHE / f"streetclip_{Path(args.sample).stem}.npz")
    emb = np.stack([prior.encoder.cache[i][1] for i in ids])
    clues = [streetclip_clue(row, prior.codes) for row in prior.country_probs(emb)]
    text_emb = prior.encoder.encode_text(ROAD_PROMPTS + EVERYDAY_PROMPTS)
    g = model.road_likeness(zero_shot_feature(emb, text_emb[:len(ROAD_PROMPTS)], text_emb[len(ROAD_PROMPTS):]))
    whole = whole_inputs("osv5m", [i for i, x in zip(ids, g) if model.reads_whole(x)], prior)
    texts = add_trained_clues(load_text_clues("osv5m", ids, borders), "osv5m", ids, list(country_cells))

    photos = Photos(get("osv5m"))
    (SITE / "img").mkdir(parents=True, exist_ok=True)
    items = []
    for j, (_, r) in enumerate(picks.iterrows()):
        im = photos.open(r["id"], r["path"])
        im.thumbnail((640, 640))
        im.save(SITE / "img" / f"{r['id']}.jpg", quality=80)
        c = {p: (cands[p][1][cands[p][0][r["id"]]], cands[p][2][cands[p][0][r["id"]]],
                 cands[p][3][cands[p][0][r["id"]]]) for p in MAP_SOURCES}
        if r["id"] in whole:  # a clearly everyday photo: all of it was read, not only its middle square
            c, clues[j] = whole[r["id"]][0], streetclip_clue(whole[r["id"]][1], prior.codes)
        st = stack(source_maps(c, clues[j], texts[j], model.settings, base, country_cells))
        w = model.weights_for(g[j])
        why = explain_photo(st, w, table, float(g[j]), model.sources, texts[j], correction)
        tlat, tlon = float(r["latitude"]), float(r["longitude"])
        maps = {"fused": view(fuse(st, w), tlat, tlon, args.max_cells)}
        for k, name in enumerate(model.sources):
            if name in VIEWS:
                maps[name] = view(fuse(st, np.eye(len(model.sources))[k]), tlat, tlon, args.max_cells)
        items.append({
            "id": r["id"], "country": country_name(r["country"]), "lat": round(tlat, 4), "lon": round(tlon, 4),
            "credit": str(r["creator_username"]), "maps": maps,
            "why": {"line": why["line"], "word": why["word"], "conf": round(why["conf"], 3),
                    "answer": country_name(why["country"]), "road_like": round(float(g[j]), 3),
                    "text": describe_text(texts[j]),
                    "sources": [{"label": (SOURCE_LABELS | LABELS)[p["source"]], "source": p["source"],
                                 "weight": round(p["weight"], 2), "push": round(p["push"], 2),
                                 "own": country_name(p["own"]), "own_p": round(p["own_p"], 3)}
                                for p in sorted(why["parts"], key=lambda p: -abs(p["push"]))]},
        })

    osv = metrics["datasets"]["osv5m"]
    every = metrics["datasets"]["im2gps3k"]
    used = "published"
    keys = ("times_blind", "top1", "top10", "cover50", "cover90", "area90_km2", "best_cell_median_miss_km",
            "country_accuracy")
    summary = [{"view": v, "label": LABELS[v], **{k: osv[used if v == "fused" else v][k] for k in keys}}
               for v in VIEWS]
    conf_rows = {d: metrics["datasets"][d][used]["country_by_confidence"] for d in ("osv5m", "im2gps3k")}
    data = {"res": res, "cell_km2": round(cell_area_km2(res)), "n_cells": num_cells(res),
            "n_test": len(test),
            "views": [{"id": v, "label": LABELS[v]} for v in VIEWS], "summary": summary,
            "everyday": {"fused": every[used]["times_blind"], "best_single": max(
                every[v]["times_blind"] for v in VIEWS if v != "fused"),
                "country_accuracy": every[used]["country_accuracy"]},
            "confidence": conf_rows, "words": words, "items": items}
    (SITE / "data.js").write_text("window.ASTROLABE = " + json.dumps(data, separators=(",", ":")) + ";\n",
                                  encoding="utf-8")
    size = (SITE / "data.js").stat().st_size / 1e6
    print(f"wrote site/data.js ({size:.1f} MB), {len(items)} images, thumbnails in site/img/")


if __name__ == "__main__":
    main()
