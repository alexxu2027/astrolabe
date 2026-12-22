"""What does blurring faces cost the image models?

Only photos with a detected face can change, so those are the ones tested. Each
model sees the same photos twice, as they are and with faces blurred. PLONK
draws at random, so both of its runs start from the same seed, and a third run
on the untouched photos with another seed shows how much is luck alone.

Needs data/faces/<dataset>.csv from scripts/find_faces.py.
Writes results/blur_cost<tag>.json (totals only, no per-photo guesses).

Usage: uv run python scripts/blur_cost.py [--dataset {im2gps3k,osv5m}] [--n 500]
"""

import argparse
import json

import numpy as np
import pandas as pd
import torch
from PIL import Image

from astrolabe.datasets import DATASETS, ROOT, get
from astrolabe.faces import blur_boxes
from astrolabe.geo import haversine_km

PRIORS = ["geoclip", "plonk", "plonk_yfcc", "streetclip", "osv5m_baseline"]


def main() -> None:
    from run_prior import load_prior

    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="im2gps3k", choices=list(DATASETS))
    ap.add_argument("--n", type=int, default=500, help="photos with faces to test (random, fixed seed)")
    args = ap.parse_args()
    ds = get(args.dataset)
    sample = pd.read_csv(ds.sample, dtype={"id": str})
    faces = pd.read_csv(ROOT / "data" / "faces" / f"{ds.name}.csv", dtype={"id": str}).dropna()
    boxes = {k: g[["x", "y", "w", "h"]].to_numpy() for k, g in faces.groupby("id")}
    hit = sample[sample["id"].isin(list(boxes))]
    test = hit.sample(min(args.n, len(hit)), random_state=0)

    plain = [Image.open(ds.images / p).convert("RGB") for p in test["path"]]
    images = {"plain": plain, "blurred": [blur_boxes(im, boxes[i]) for im, i in zip(plain, test["id"])]}

    def distances(prior, variant: str, seed: int) -> np.ndarray:
        if hasattr(prior, "generator"):
            prior.generator.manual_seed(seed)
        kw = [{"keys": [f"{variant}/{i}" for i in test["id"]]}] if hasattr(prior, "encoder") else [{}]
        keys, tops = kw[0].get("keys"), []
        for s in range(0, len(test), 16):
            batch = images[variant][s:s + 16]
            out = prior.predict(batch, keys=keys[s:s + 16]) if keys else prior.predict(batch)
            tops += [o.top for o in out]
        lat, lon = np.array(tops).T
        return haversine_km(test["latitude"].to_numpy(), test["longitude"].to_numpy(), lat, lon)

    report = {"dataset": ds.name, "photos": len(sample), "photos_with_faces": len(hit), "tested": len(test), "models": {}}
    rng = np.random.default_rng(0)
    for name in PRIORS:
        prior = load_prior(name, sample["id"])
        d = {"plain": distances(prior, "plain", 0), "blurred": distances(prior, "blurred", 0)}
        if hasattr(prior, "generator"):
            d["plain_other_seed"] = distances(prior, "plain", 1)
        res = {}
        for k, v in d.items():
            res[k] = {"within_200km": float((v <= 200).mean()), "within_750km": float((v <= 750).mean()), "median_km": float(np.median(v))}
        diff = (d["blurred"] <= 200).astype(float) - (d["plain"] <= 200)
        boot = rng.choice(diff, (2000, len(diff))).mean(axis=1)
        res["change_within_200km"] = [float(diff.mean()), *np.percentile(boot, [2.5, 97.5]).tolist()]
        report["models"][name] = res
        print(name, json.dumps(res), flush=True)
        del prior
        torch.cuda.empty_cache()
    (ROOT / "results" / f"blur_cost{ds.tag}.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
