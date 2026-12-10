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

Writes results/maps_comparison.md and results/map_settings.json.

Usage: uv run python scripts/score_maps.py [--res 3]
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import h3
import numpy as np
import pandas as pd

from astrolabe.geo import haversine_km
from astrolabe.hexmap import HexMap, cell_area_km2, from_points, num_cells

ROOT = Path(__file__).resolve().parents[1]
CAND = ROOT / "data" / "candidates"
RESULTS = ROOT / "results"
PRIORS = ["plonk", "osv5m_baseline", "geoclip"]
LABELS = {"plonk": "PLONK", "osv5m_baseline": "OSV-5M baseline", "geoclip": "GeoCLIP"}
BANDWIDTHS_KM = [25, 50, 100, 200, 400]
BACKGROUNDS = [0.001, 0.01, 0.03, 0.1, 0.3, 0.5]


def one_image(args, res: int, bandwidth_km: float) -> dict:
    """Everything needed to score one image's map at any background share."""
    lats, lons, w, tlat, tlon = args
    m = from_points(lats, lons, w, res=res, bandwidth_km=bandwidth_km, background=0.0)
    true_cell = h3.latlng_to_cell(tlat, tlon, res)
    hit = np.flatnonzero(m.cells == true_cell)
    blat, blon = m.top
    rank = int(hit[0]) + 1 if hit.size else None
    # Region stats for every background share here, so only small numbers go back.
    # Mixing in background b just rescales the explicit map by (1 - b).
    regions = {}
    for b in BACKGROUNDS:
        mb = HexMap(res=res, cells=m.cells, probs=(1 - b) * m.probs, background=b)
        for mass in (0.5, 0.9):
            regions[(b, mass)] = (mb.region(mass)[0], mb.contains(tlat, tlon, mass))
    return {
        "q_true": float(m.probs[hit[0]]) if hit.size else 0.0,
        "rank": rank,
        "regions": regions,
        "best_miss_km": float(haversine_km(tlat, tlon, blat, blon)),
    }


def summarize(rows: list[dict], b: float, res: int) -> dict:
    n_total = num_cells(res)
    p_true = np.array([(1 - b) * r["q_true"] + b / n_total for r in rows])
    log_score = float(np.mean(np.log(p_true)))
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
    ap.add_argument("--sample", default="eval/osv5m_sample_2000.csv")
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()

    truth = pd.read_csv(ROOT / args.sample, dtype={"id": str}).set_index("id")
    report, settings = {}, {"res": args.res, "split": "tune = even image id, test = odd image id"}
    for name in PRIORS:
        f = CAND / f"{name}.npz"
        if not f.exists():
            print(f"skip {name}: no {f.relative_to(ROOT)}")
            continue
        d = np.load(f, allow_pickle=False)
        ids = [str(i) for i in d["ids"]]
        t = truth.loc[ids]
        tune = np.array([int(i) % 2 == 0 for i in ids])
        jobs = list(zip(d["lats"], d["lons"], d["weights"], t["latitude"], t["longitude"]))

        per_bw = {}
        with ProcessPoolExecutor(args.workers) as ex:
            for bw in BANDWIDTHS_KM:
                per_bw[bw] = list(ex.map(partial(one_image, res=args.res, bandwidth_km=bw), jobs, chunksize=20))
                print(f"{name}: bandwidth {bw} km done")

        grid = []
        for bw, rows in per_bw.items():
            tune_rows = [r for r, k in zip(rows, tune) if k]
            for b in BACKGROUNDS:
                p = np.array([(1 - b) * r["q_true"] + b / num_cells(args.res) for r in tune_rows])
                grid.append({"bandwidth_km": bw, "background": b, "tune_log_score": float(np.mean(np.log(p)))})
        best = max(grid, key=lambda g: g["tune_log_score"])
        test_rows = [r for r, k in zip(per_bw[best["bandwidth_km"]], tune) if not k]
        m = summarize(test_rows, best["background"], args.res)
        m.update({"bandwidth_km": best["bandwidth_km"], "background": best["background"],
                  "n_test": len(test_rows), "n_candidates": int(d["lats"].shape[1])})
        report[name] = {"test": m, "grid": grid}
        settings[name] = {"bandwidth_km": best["bandwidth_km"], "background": best["background"]}

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "map_settings.json").write_text(json.dumps(settings, indent=2), encoding="utf-8")
    (RESULTS / "maps_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    area = cell_area_km2(args.res)
    lines = [
        "# Probability maps",
        "",
        f"H3 resolution {args.res}: {num_cells(args.res):,} cells on Earth, about {area:,.0f} km² each. "
        "Settings chosen on the tune half (even image ids), scored on the test half (odd ids). "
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
    (RESULTS / "maps_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
