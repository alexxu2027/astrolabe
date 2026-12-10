"""Run an image prior over the evaluation sample and save its guesses.

Writes results/<prior>_predictions.csv (truth and top guess per image) and
results/<prior>_run.json (timing and machine info). Then run scripts/score.py
to compute metrics for every prior and the comparison table.

Usage: uv run python scripts/run_prior.py --prior {geoclip,plonk,plonk_yfcc,streetclip,osv5m_baseline}
           [--dataset {osv5m,im2gps3k}] [--limit N]
"""

import argparse
import inspect
import json
import platform
import time
from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
OSV = ROOT / "data" / "osv5m"
CACHE = ROOT / "data" / "cache"
PRIORS = ["geoclip", "plonk", "plonk_yfcc", "streetclip", "osv5m_baseline"]


def load_prior(name: str, sample_ids):
    if name == "geoclip":
        from astrolabe.priors.geoclip_prior import GeoCLIPPrior
        return GeoCLIPPrior()
    if name == "plonk":
        from astrolabe.priors.plonk_prior import PlonkPrior
        return PlonkPrior()
    if name == "plonk_yfcc":
        from astrolabe.priors.plonk_prior import PlonkPrior
        return PlonkPrior(checkpoint="yfcc")
    if name == "streetclip":
        from astrolabe.countries import CountryLookup
        from astrolabe.priors.streetclip_prior import StreetCLIPPrior
        return StreetCLIPPrior(CountryLookup(OSV / "test.csv", exclude_ids=sample_ids))
    if name == "osv5m_baseline":
        from astrolabe.priors.osv5m_baseline_prior import OSV5MBaselinePrior
        return OSV5MBaselinePrior()
    raise ValueError(f"unknown prior {name!r}; choose from {PRIORS}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prior", required=True, choices=PRIORS)
    ap.add_argument("--dataset", default="osv5m", choices=["osv5m", "im2gps3k"])
    ap.add_argument("--limit", type=int, default=None, help="only the first N images (smoke test)")
    ap.add_argument("--batch-size", type=int, default=None, help="images per batch (lower uses less memory)")
    ap.add_argument("--save-every", type=int, default=5, help="save progress every N batches")
    args = ap.parse_args()

    from astrolabe.datasets import get
    ds = get(args.dataset)
    sample = pd.read_csv(ds.sample, dtype={"id": str})
    if args.limit:
        sample = sample.head(args.limit)

    t0 = time.perf_counter()
    prior = load_prior(args.prior, sample["id"])
    load_s = time.perf_counter() - t0

    # Priors that share an image encoder reuse its cached outputs.
    encoder = getattr(prior, "encoder", None)
    enc_name = type(encoder).__name__.removesuffix("Encoder").lower() if encoder is not None else ""
    cache_file = CACHE / f"{enc_name}_{ds.sample.stem}.npz"
    cache_at_start = encoder is not None and cache_file.exists()
    if cache_at_start:
        print(f"loaded {encoder.load_cache(cache_file)} cached {enc_name} encodings")
    takes_keys = "keys" in inspect.signature(prior.predict).parameters

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    suffix = ds.tag + (f"_limit{args.limit}" if args.limit else "")
    final_csv = out_dir / f"{args.prior}{suffix}_predictions.csv"
    partial_csv = out_dir / f"{args.prior}{suffix}_predictions.partial.csv"

    # Resume: keep earlier rows and skip images already done.
    rows, infer_s, done_before = [], 0.0, 0
    if partial_csv.exists():
        rows = pd.read_csv(partial_csv, dtype={"id": str}).to_dict("records")
        done_before = len(rows)
        print(f"resuming: {done_before} images already done")
    done = {r["id"] for r in rows}
    todo = sample[~sample["id"].isin(done)]

    def checkpoint() -> None:
        pd.DataFrame(rows).to_csv(partial_csv, index=False, float_format="%.5f")
        if encoder is not None and not args.limit:
            CACHE.mkdir(parents=True, exist_ok=True)
            encoder.save_cache(cache_file)

    bs = args.batch_size or getattr(prior, "batch_size", 16)
    for n_batch, start in enumerate(tqdm(range(0, len(todo), bs), desc=args.prior), start=1):
        chunk = todo.iloc[start : start + bs]
        images = []
        for p in chunk["path"]:
            with Image.open(ds.images / p) as im:
                images.append(im.convert("RGB"))
        t = time.perf_counter()
        outs = prior.predict(images, keys=list(chunk["id"])) if takes_keys else prior.predict(images)
        infer_s += time.perf_counter() - t
        for (_, r), o in zip(chunk.iterrows(), outs):
            lat, lon = o.top
            rows.append({"id": r["id"], "country": r["country"], "true_lat": r["latitude"], "true_lon": r["longitude"],
                         "pred_lat": lat, "pred_lon": lon, "top_weight": float(o.weights.max())})
        if n_batch % args.save_every == 0:
            checkpoint()

    checkpoint()
    order = {k: i for i, k in enumerate(sample["id"])}
    pd.DataFrame(rows).sort_values("id", key=lambda c: c.map(order)).to_csv(final_csv, index=False, float_format="%.5f")
    partial_csv.unlink()
    run = {
        "prior": args.prior,
        "dataset": ds.name,
        "n": len(rows),
        "load_seconds": round(load_s, 1),
        "seconds_per_image": round(infer_s / max(1, len(rows) - done_before), 3),
        "note": "seconds_per_image excludes image encoding that was served from the shared cache"
        if cache_at_start else "",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "machine": platform.machine(),
        "python": platform.python_version(),
        "torch": torch.__version__,
    }
    (out_dir / f"{args.prior}{suffix}_run.json").write_text(json.dumps(run, indent=2))
    print(json.dumps(run, indent=2))


if __name__ == "__main__":
    main()
