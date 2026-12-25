"""Every image model's answers for three views of each tune photo (docs/plan_views.md). Scores nothing. Local only.

scripts/fuse.py needs both halves: run it once plain and once with --half test.

Writes data/blurred/views/<model>_<set>.npz, one file at a time, and skips files that exist. PLONK also draws twice
more for the middle view, so that both sides of the comparison have the same number of draws.

Usage: python scripts/gpu.py -- python scripts/view_candidates.py [--limit 8 --out some/folder]
       --half test   the test photos that are clearly everyday photos (docs/plan_views_everyday.md), to views_test/
       --dataset sealed_everyday   the same for a sealed set, to views/ (only scripts/open_sealed.py runs this)
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from build_candidates import load
from tqdm import tqdm

from astrolabe.datasets import BLURRED, CACHE, DATASETS, ROOT, SEALED, Photos, get
from astrolabe.halves import tune_mask
from astrolabe.views import EVERYDAY_BELOW, views

MODELS = ("streetclip", "plonk", "plonk_yfcc", "osv5m_baseline", "geoclip")


def run(name: str, model, rows: pd.DataFrame, photos: Photos) -> dict:
    keep: dict[str, list] = {}
    for start in tqdm(range(0, len(rows), 5), desc=name, mininterval=30):
        part = rows.iloc[start:start + 5]
        ims = [v for i, p in zip(part["id"], part["path"]) for v in views(photos.open(i, p))]
        if name == "streetclip":
            keep.setdefault("emb", []).append(model.encode(ims)[1].reshape(len(part), 3, -1))
            continue
        if name.startswith("plonk"):
            keys = [str(k) for k in range(len(ims))]  # encode once, draw several times
            first = model.predict(ims, keys)
            more = [model.predict(ims[::3], keys[::3]) for _ in range(2)]
            model.encoder.cache.clear()
            outs = [o for k in range(len(part)) for o in (*first[3 * k:3 * k + 3], more[0][k], more[1][k])]
        else:
            outs = model.predict(ims)
        n = len(outs) // len(part)  # 3, or 5 for PLONK: middle, one end, other end, middle, middle
        for k in ("lats", "lons", "weights"):
            keep.setdefault(k, []).append(np.stack([getattr(o, k) for o in outs]).reshape(len(part), n, -1))
    out = {k: np.concatenate(v) for k, v in keep.items()}
    if name.startswith("plonk"):
        out["weights"] = np.full_like(out["weights"], 1 / out["weights"].shape[-1])  # draws count equally
    return out


def everyday_ones(ds, s: pd.DataFrame) -> pd.DataFrame:
    """The photos of a sealed set that the published model reads whole, by its own road-photo switch."""
    from astrolabe.encoders import StreetCLIPEncoder
    from astrolabe.fusion import FusionModel, zero_shot_feature
    from astrolabe.sources import EVERYDAY_PROMPTS, ROAD_PROMPTS

    model, enc = FusionModel.load(ROOT / "results" / "fusion_model.json"), StreetCLIPEncoder.shared()
    enc.load_cache(CACHE / f"streetclip_{ds.sample.stem}.npz")
    emb = np.stack([enc.cache[i][1] for i in s["id"]])
    enc.cache.clear()
    g = model.road_likeness(zero_shot_feature(emb, enc.encode_text(ROAD_PROMPTS), enc.encode_text(EVERYDAY_PROMPTS)))
    return s[[model.reads_whole(x) for x in g]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    ap.add_argument("--half", choices=("tune", "test"), default="tune")
    ap.add_argument("--dataset", choices=list(SEALED))
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    a.out = a.out or BLURRED / ("views" if a.half == "tune" else "views_test")
    a.out.mkdir(parents=True, exist_ok=True)
    for name in MODELS:
        todo = [d for d in ([a.dataset] if a.dataset else DATASETS) if not (a.out / f"{name}_{d}.npz").exists()]
        if not todo:
            continue
        if name == "streetclip":
            from astrolabe.encoders import StreetCLIPEncoder
            model = StreetCLIPEncoder.shared()
        else:
            model = load(name)[0]
        for d in todo:
            ds, t = get(d), time.time()
            s = pd.read_csv(ds.sample, dtype={"id": str}, keep_default_na=False)
            rows = everyday_ones(ds, s) if a.dataset else s[tune_mask(s)]
            if a.half == "test":
                f = pd.read_csv(BLURRED / f"fused_scores_{d}.csv", dtype={"id": str}, keep_default_na=False).query("half == 'test'")
                rows = s[~tune_mask(s) & s["id"].isin(f["id"][f["road_like"] < EVERYDAY_BELOW])]
            rows = rows.head(a.limit) if a.limit else rows
            out, part = run(name, model, rows, Photos(ds)), a.out / f"{name}_{d}.part.npz"
            np.savez_compressed(part, ids=rows["id"].to_numpy(dtype=str), **out)
            part.replace(a.out / f"{name}_{d}.npz")
            print(f"{name} {d}: {len(rows)} photos, {(time.time() - t) / len(rows):.2f} s each", flush=True)
        del model


if __name__ == "__main__":
    main()
