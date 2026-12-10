"""Save each prior's full set of candidate places for every sample image.

Phase 1 kept only each prior's top guess. A probability map needs the whole
spread, so this asks each prior for many more candidates than run_prior.py does
and saves them to data/candidates/<prior>.npz (gitignored; rebuild any time):

  plonk           256 random draws per image, equal weight each. These are
                  samples from PLONK's distribution, so the map is their
                  density. (run_prior.py weights each draw by its density to
                  pick a mode; using those weights here would count density twice.)
  plonk_yfcc      PLONK's Flickr checkpoint, the same way
  osv5m_baseline  its 200 most likely quadtree cells, at their regressed points
  geoclip         its 1,000 most likely gallery points (of 100,000)

StreetCLIP is left out: it only knows country centres, so it belongs in Phase 3
as a country clue, not as a map.

The Phase 1 point guesses and results/comparison.md are not touched.

Usage: uv run python scripts/build_candidates.py [--dataset {osv5m,im2gps3k}]
           [--priors plonk plonk_yfcc osv5m_baseline geoclip] [--limit N]
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
OSV = ROOT / "data" / "osv5m"
OUT = ROOT / "data" / "candidates"
CACHE = ROOT / "data" / "cache"


def load(name: str):
    """Returns (prior, equal_weights)."""
    if name in ("plonk", "plonk_yfcc"):
        from astrolabe.priors.plonk_prior import PlonkPrior
        return PlonkPrior(checkpoint="osv5m" if name == "plonk" else "yfcc", n_samples=256), True
    if name == "osv5m_baseline":
        from astrolabe.priors.osv5m_baseline_prior import OSV5MBaselinePrior
        return OSV5MBaselinePrior(top_k=200), False
    if name == "geoclip":
        from astrolabe.priors.geoclip_prior import GeoCLIPPrior
        return GeoCLIPPrior(top_k=1000), False
    raise ValueError(f"unknown prior {name!r}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--priors", nargs="+", default=["plonk", "plonk_yfcc", "osv5m_baseline", "geoclip"])
    ap.add_argument("--dataset", default="osv5m", choices=["osv5m", "im2gps3k"])
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    from astrolabe.datasets import get
    ds = get(args.dataset)
    sample = pd.read_csv(ds.sample, dtype={"id": str})
    if args.limit:
        sample = sample.head(args.limit)
    OUT.mkdir(parents=True, exist_ok=True)

    for name in args.priors:
        prior, equal = load(name)
        encoder = getattr(prior, "encoder", None)
        enc_name = type(encoder).__name__.removesuffix("Encoder").lower() if encoder is not None else ""
        cache_file = CACHE / f"{enc_name}_{ds.sample.stem}.npz"
        if encoder is not None and cache_file.exists():
            encoder.load_cache(cache_file)
        bs = getattr(prior, "batch_size", 16)
        lats, lons, weights = [], [], []
        t0 = time.perf_counter()
        for start in tqdm(range(0, len(sample), bs), desc=name):
            chunk = sample.iloc[start : start + bs]
            images = []
            for p in chunk["path"]:
                with Image.open(ds.images / p) as im:
                    images.append(im.convert("RGB"))
            keys = list(chunk["id"])
            outs = prior.predict(images, keys=keys) if encoder is not None else prior.predict(images)
            for o in outs:
                lats.append(o.lats)
                lons.append(o.lons)
                weights.append(np.full(len(o.weights), 1.0 / len(o.weights)) if equal else o.weights)
        suffix = ds.tag + (f"_limit{args.limit}" if args.limit else "")
        path = OUT / f"{name}{suffix}.npz"
        # ids as plain strings, so the file loads without pickle
        np.savez_compressed(path, ids=sample["id"].to_numpy(dtype=str), lats=np.stack(lats), lons=np.stack(lons),
                            weights=np.stack(weights))
        print(f"{name}: {len(sample)} images, {len(lats[0])} candidates each, "
              f"{time.perf_counter() - t0:.0f} s -> {path.relative_to(ROOT)}")
        del prior


if __name__ == "__main__":
    main()
