"""Score every prior's saved guesses and write the comparison table.

For each results/<prior>_predictions.csv: distances, threshold shares, median
miss, GeoScore, and country accuracy (the guess's country from CountryLookup,
compared with the true OSV-5M country). Writes results/<prior>_metrics.json
and results/comparison.md.

Usage: uv run python scripts/score.py [--sample eval/osv5m_sample_2000.csv]
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from astrolabe.countries import CountryLookup
from astrolabe.geo import geoscore, haversine_km, summarize

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
ORDER = ["geoclip", "plonk", "streetclip", "osv5m_baseline"]
LABELS = {"geoclip": "GeoCLIP", "plonk": "PLONK (OSV-5M)", "streetclip": "StreetCLIP (zero-shot countries)",
          "osv5m_baseline": "OSV-5M baseline"}


def score_one(pred: pd.DataFrame, lookup: CountryLookup) -> tuple[pd.DataFrame, dict]:
    pred = pred.copy()
    pred["dist_km"] = haversine_km(pred.true_lat, pred.true_lon, pred.pred_lat, pred.pred_lon)
    pred["geoscore"] = geoscore(pred.dist_km)
    pred["pred_country"] = lookup.country_of(pred.pred_lat, pred.pred_lon)
    pred["country_ok"] = pred["pred_country"] == pred["country"]
    m = summarize(pred["dist_km"])
    m["country_accuracy"] = float(pred["country_ok"].mean())
    # Averages over countries, so each country counts once on the balanced sample.
    per_country = pred.groupby("country")
    m["country_accuracy_country_avg"] = float(per_country["country_ok"].mean().mean())
    m["geoscore_country_avg"] = float(per_country["geoscore"].mean().mean())
    return pred, m


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="eval/osv5m_sample_2000.csv")
    args = ap.parse_args()

    sample_ids = pd.read_csv(ROOT / args.sample, dtype={"id": str})["id"]
    lookup = CountryLookup(ROOT / "data" / "osv5m" / "test.csv", exclude_ids=sample_ids)

    table = []
    for name in ORDER:
        f = RESULTS / f"{name}_predictions.csv"
        if not f.exists():
            continue
        pred, m = score_one(pd.read_csv(f, dtype={"id": str}), lookup)
        pred.to_csv(f, index=False, float_format="%.5f")
        run_f = RESULTS / f"{name}_run.json"
        if run_f.exists():
            m.update(json.loads(run_f.read_text()))
        (RESULTS / f"{name}_metrics.json").write_text(json.dumps(m, indent=2))
        table.append((name, m))

    lines = [
        "# Prior comparison",
        "",
        f"Sample: `{args.sample}` ({table[0][1]['n']:,} street-level images, balanced across countries). "
        "Higher is better except the median miss. Seconds per image are on the machine shown.",
        "",
        "| Model | Right country | Within 1 km | 25 km | 200 km | 750 km | 2,500 km | Median miss | GeoScore | s / image |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, m in table:
        lines.append(
            f"| {LABELS[name]} | {pct(m['country_accuracy'])} | {pct(m['within_1km'])} | {pct(m['within_25km'])} | "
            f"{pct(m['within_200km'])} | {pct(m['within_750km'])} | {pct(m['within_2500km'])} | "
            f"{m['median_km']:,.0f} km | {m['geoscore']:,.0f} | {m.get('seconds_per_image', float('nan')):.2f} |"
        )
    (RESULTS / "comparison.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
