"""Run an image prior over the evaluation sample and score it.

Writes:
  results/<prior>_predictions.csv  one row per image: truth, top guess, miss in km
  results/<prior>_metrics.json     headline metrics plus timing and machine info

Usage: uv run python scripts/run_prior.py --prior geoclip [--sample eval/osv5m_sample_2000.csv] [--limit N]
"""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

from astrolabe.geo import geoscore, haversine_km, summarize

ROOT = Path(__file__).resolve().parents[1]
OSV = ROOT / "data" / "osv5m"


def load_prior(name: str):
    if name == "geoclip":
        from astrolabe.priors.geoclip_prior import GeoCLIPPrior

        return GeoCLIPPrior()
    raise ValueError(f"unknown prior: {name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prior", default="geoclip")
    ap.add_argument("--sample", default="eval/osv5m_sample_2000.csv")
    ap.add_argument("--limit", type=int, default=None, help="score only the first N images (smoke test)")
    args = ap.parse_args()

    sample = pd.read_csv(ROOT / args.sample, dtype={"id": str})
    if args.limit:
        sample = sample.head(args.limit)

    t0 = time.perf_counter()
    prior = load_prior(args.prior)
    load_s = time.perf_counter() - t0

    batch = getattr(prior, "batch_size", 16)
    rows, infer_s = [], 0.0
    for start in tqdm(range(0, len(sample), batch), desc=args.prior):
        chunk = sample.iloc[start : start + batch]
        images = []
        for p in chunk["path"]:
            with Image.open(OSV / p) as im:
                images.append(im.convert("RGB"))
        t = time.perf_counter()
        outs = prior.predict(images)
        infer_s += time.perf_counter() - t
        for (_, r), o in zip(chunk.iterrows(), outs):
            lat, lon = o.top
            rows.append({"id": r["id"], "country": r["country"], "true_lat": r["latitude"], "true_lon": r["longitude"],
                         "pred_lat": lat, "pred_lon": lon, "top_weight": float(o.weights.max())})

    pred = pd.DataFrame(rows)
    pred["dist_km"] = haversine_km(pred.true_lat, pred.true_lon, pred.pred_lat, pred.pred_lon)
    pred["geoscore"] = geoscore(pred.dist_km)

    metrics = summarize(pred["dist_km"])
    # Per-country GeoScore, averaged over countries, so the balanced sample is read fairly.
    metrics["geoscore_country_avg"] = float(pred.groupby("country")["geoscore"].mean().mean())
    metrics.update({
        "prior": args.prior,
        "sample": args.sample,
        "load_seconds": round(load_s, 1),
        "seconds_per_image": round(infer_s / len(pred), 3),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "machine": platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
    })

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    suffix = f"_limit{args.limit}" if args.limit else ""
    pred.to_csv(out_dir / f"{args.prior}{suffix}_predictions.csv", index=False, float_format="%.5f")
    (out_dir / f"{args.prior}{suffix}_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
