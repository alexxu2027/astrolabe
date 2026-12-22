"""Score each prior's probability map, and pick its map settings fairly.

A map is built from a prior's candidates (scripts/build_candidates.py) with
two settings: the kernel bandwidth (how far each candidate's weight spreads)
and the background share (spread evenly over Earth so nothing is zero).

The sample is split in two by image id. Settings are chosen on the "tune"
half by the log score, then every number in the report comes from the other
"test" half, so the choice can't flatter the results.

Measures, all at H3 resolution 3 (cells about 12,400 km², ~110 km across):
  log score        mean natural log of the probability on the true cell. The
                   standard measure for maps that will be multiplied together.
  x blind          the same, as "how many times more probability than an even
                   spread over all 41,162 cells" (geometric mean).
  top-1 / top-10   true cell is the most likely cell / among the 10 most likely
  50% / 90% region the smallest set of cells holding that much probability:
                   how often it contains the truth (ideally 50% / 90%) and its
                   median size in km²
  best-cell miss   median distance from the most likely cell's centre to the truth

Writes results/maps_comparison<tag>.md, maps_metrics<tag>.json and
map_settings<tag>.json, where the tag names the test set ("" for OSV-5M,
"_im2gps3k") plus "_land" for the land background.

Usage: uv run python scripts/score_maps.py [--dataset {osv5m,im2gps3k}] [--base {uniform,land}] [--res 3]
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import zlib

import h3
import numpy as np
import pandas as pd

from astrolabe.datasets import CANDIDATES as CAND
from astrolabe.geo import haversine_km
from astrolabe.hexmap import Base, HexMap, cell_area_km2, from_points, num_cells

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
PRIORS = ["plonk", "plonk_yfcc", "osv5m_baseline", "geoclip"]
LABELS = {"plonk": "PLONK (road)", "plonk_yfcc": "PLONK (Flickr)", "osv5m_baseline": "OSV-5M baseline",
          "geoclip": "GeoCLIP"}
BANDWIDTHS_KM = [25, 50, 100, 200, 400]
BACKGROUNDS = [0.001, 0.01, 0.03, 0.1, 0.3, 0.5]


def is_tune(image_id: str) -> bool:
    """The tune/test split. Numeric ids (OSV-5M): even = tune, as in Phase 2.
    Other ids (Im2GPS3k file names): a fixed hash of the id."""
    return int(image_id) % 2 == 0 if image_id.isdigit() else zlib.crc32(image_id.encode()) % 2 == 0


def one_image(args, res: int, bandwidth_km: float, base: Base) -> dict:
    """Everything needed to score one image's map at any background share."""
    lats, lons, w, tlat, tlon = args
    m = from_points(lats, lons, w, res=res, bandwidth_km=bandwidth_km, background=0.0)
    true_cell = h3.latlng_to_cell(tlat, tlon, res)
    v_true = base.tiers[base.tier_of(true_cell)][0]  # background value of the true cell, per unit of background
    hit = np.flatnonzero(m.cells == true_cell)
    blat, blon = m.top
    rank = int(hit[0]) + 1 if hit.size else None
    # Region stats for every background share here, so only small numbers go back.
    # Mixing in background b just rescales the explicit map by (1 - b).
    regions = {}
    for b in BACKGROUNDS:
        mb = HexMap(res=res, cells=m.cells, probs=(1 - b) * m.probs, background=b, base=base)
        for mass in (0.5, 0.9):
            regions[(b, mass)] = (mb.region(mass)[0], mb.contains(tlat, tlon, mass))
    return {
        "q_true": float(m.probs[hit[0]]) if hit.size else 0.0,
        "v_true": v_true,
        "rank": rank,
        "regions": regions,
        "best_miss_km": float(haversine_km(tlat, tlon, blat, blon)),
    }


def p_true(rows: list[dict], b: float) -> np.ndarray:
    """Probability each map puts on the true cell, with background share b."""
    return np.array([(1 - b) * r["q_true"] + b * r["v_true"] for r in rows])


def summarize(rows: list[dict], b: float, res: int) -> dict:
    n_total = num_cells(res)
    p = p_true(rows, b)
    log_score = float(np.mean(np.log(p)))
    ranks = [r["rank"] for r in rows]
    out = {
        "log_score": log_score,
        "times_blind": float(np.exp(log_score + np.log(n_total))),
        "top1": float(np.mean([r is not None and r <= 1 for r in ranks])),
        "top10": float(np.mean([r is not None and r <= 10 for r in ranks])),
        "best_cell_median_miss_km": float(np.median([r["best_miss_km"] for r in rows])),
    }
    area = cell_area_km2(res)
    for mass in (0.5, 0.9):
        st = [r["regions"][(b, mass)] for r in rows]
        out[f"cover{int(mass * 100)}"] = float(np.mean([s[1] for s in st]))
        out[f"area{int(mass * 100)}_km2"] = float(np.median([s[0] for s in st]) * area)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", type=int, default=3)
    ap.add_argument("--dataset", default="osv5m", choices=["osv5m", "im2gps3k"])
    ap.add_argument("--base", default="uniform", choices=["uniform", "land"],
                    help="spread the background over every cell, or mostly over land")
    ap.add_argument("--sea-share", type=float, default=0.02, help="with --base land: background share left for sea")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    from astrolabe.datasets import get
    ds = get(args.dataset)
    if args.base == "land":
        from astrolabe.borders import Borders
        base = Base(args.res, frozenset().union(*Borders().cells(args.res).values()), sea_share=args.sea_share)
    else:
        base = Base(args.res)
    out_tag = ds.tag + ("_land" if args.base == "land" else "")

    truth = pd.read_csv(ds.sample, dtype={"id": str}).set_index("id")
    report = {}
    settings = {"res": args.res, "dataset": ds.name, "base": args.base,
                "sea_share": args.sea_share if args.base == "land" else None,
                "split": "tune = even numeric id or even crc32 of the id; test = the rest"}
    for name in PRIORS:
        f = CAND / f"{name}{ds.tag}.npz"
        if not f.exists():
            print(f"skip {name}: no {f.relative_to(ROOT)}")
            continue
        d = np.load(f, allow_pickle=False)
        ids = [str(i) for i in d["ids"]]
        t = truth.loc[ids]
        tune = np.array([is_tune(i) for i in ids])
        jobs = list(zip(d["lats"], d["lons"], d["weights"], t["latitude"], t["longitude"]))

        per_bw = {}
        with ProcessPoolExecutor(args.workers) as ex:
            for bw in BANDWIDTHS_KM:
                per_bw[bw] = list(ex.map(partial(one_image, res=args.res, bandwidth_km=bw, base=base), jobs,
                                         chunksize=20))
                print(f"{name}: bandwidth {bw} km done")

        grid = []
        for bw, rows in per_bw.items():
            tune_rows = [r for r, k in zip(rows, tune) if k]
            for b in BACKGROUNDS:
                grid.append({"bandwidth_km": bw, "background": b,
                             "tune_log_score": float(np.mean(np.log(p_true(tune_rows, b))))})
        best = max(grid, key=lambda g: g["tune_log_score"])
        test_rows = [r for r, k in zip(per_bw[best["bandwidth_km"]], tune) if not k]
        m = summarize(test_rows, best["background"], args.res)
        m.update({"bandwidth_km": best["bandwidth_km"], "background": best["background"],
                  "n_test": len(test_rows), "n_candidates": int(d["lats"].shape[1])})
        report[name] = {"test": m, "grid": grid}
        settings[name] = {"bandwidth_km": best["bandwidth_km"], "background": best["background"]}

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"map_settings{out_tag}.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    (RESULTS / f"maps_metrics{out_tag}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    area = cell_area_km2(args.res)
    lines = [
        "# Probability maps",
        "",
        f"{ds.label}. Background: "
        + ("evenly over every cell on Earth. " if args.base == "uniform"
           else f"over land ({len(base.land):,} cells), with {args.sea_share:.0%} of it over every cell. ")
        + f"H3 resolution {args.res}: {num_cells(args.res):,} cells on Earth, about {area:,.0f} km² each. "
        "Settings chosen on the tune half of the photos, scored on the other half. "
        "See `scripts/score_maps.py` for what each column means.",
        "",
        "| Model | Bandwidth | Background | Log score | x blind | Top-1 cell | Top-10 cells | "
        "50% region holds truth | 50% region size | 90% region holds truth | 90% region size | Best-cell miss |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name in PRIORS:
        if name not in report:
            continue
        m = report[name]["test"]
        lines.append(
            f"| {LABELS[name]} | {m['bandwidth_km']} km | {m['background']} | {m['log_score']:.2f} | "
            f"{m['times_blind']:,.0f} | {100 * m['top1']:.1f}% | {100 * m['top10']:.1f}% | "
            f"{100 * m['cover50']:.0f}% | {m['area50_km2']:,.0f} km² | {100 * m['cover90']:.0f}% | "
            f"{m['area90_km2']:,.0f} km² | {m['best_cell_median_miss_km']:,.0f} km |"
        )
    (RESULTS / f"maps_comparison{out_tag}.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
