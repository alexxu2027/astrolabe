"""How good is the average of the five driving-side models, which a live photo gets?

Scored on training-set photos from the map areas that every one of the five
skipped (5% of areas, driveside.split), so no model has seen them. No test
photo is used. Their countries were seen by four of the five models, as a live
photo's country will be, so this is the right setting for live use and must not
be compared with the published scores, which are for countries never seen.

The confidence is fitted on half of those areas' photographers and checked on
the other half. Writes results/drive_side_live.json.

Usage: uv run python scripts/score_drive_side_live.py [--photos 6000]
"""

import argparse
import json
import zlib

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from astrolabe.calibrate import calibration_gap, fit_temperature, sigmoid
from astrolabe.datasets import ROOT
from astrolabe.driveside import DriveSide, by_country, fold_logits, load_fold_models, load_manifest, split, weights
from astrolabe.trainset import BIG


def unseen_by_all(df: pd.DataFrame, share: float) -> pd.DataFrame:
    """Photos in the areas kept out of every model's training, whatever countries it skipped."""
    return df[split(df, [], share) == "val"].reset_index(drop=True)


def summary(df: pd.DataFrame, logit: np.ndarray, temperature: float) -> dict:
    p = sigmoid(logit / temperature)
    ok = (logit > 0) == df["drives_left"].to_numpy(bool)
    big = (df.groupby("country")["id"].transform("size") >= 10).to_numpy()
    r = by_country(df[big], ok[big])
    return {k: r[k] for k in ("accuracy", "range95", "left_countries", "right_countries", "photos")} | {
        "calibration_gap": calibration_gap(np.maximum(p, 1 - p), ok, edges=(0.5, 0.6, 0.7, 0.8, 0.9, 1.0))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--photos", type=int, default=6000)
    args = ap.parse_args()
    import duckdb

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    models, cfg = load_fold_models(BIG / "runs", dev)
    df = unseen_by_all(load_manifest(BIG / "manifest"), cfg.val_share)
    df = df.sample(min(args.photos, len(df)), random_state=0).sort_values("id").reset_index(drop=True)
    who = duckdb.sql(f"SELECT id, creator_username AS who FROM read_parquet('{(BIG / 'osv5m_train' / 'labels.parquet').as_posix()}') "
                     "SEMI JOIN df USING (id)").df().set_index("id")["who"].fillna("")
    fit = np.array([zlib.crc32(who[i].encode()) % 2 == 0 for i in df["id"]])
    data = DriveSide(df, BIG / "train320", cfg.height, cfg.width, False)
    z = torch.cat([fold_logits(models, x, dev) for x, _ in DataLoader(data, batch_size=48, num_workers=3)]).numpy()
    mean = z.mean(1)
    t = fit_temperature(mean[fit], df["drives_left"][fit], weights(df[fit]))
    rest = df[~fit]
    out = {"temperature": t, "fitted_on": int(fit.sum()), "average_of_five": summary(rest, mean[~fit], t),
           "single_models": [summary(rest, z[~fit, k], t)["accuracy"] for k in range(z.shape[1])]}
    (ROOT / "results" / "drive_side_live.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
