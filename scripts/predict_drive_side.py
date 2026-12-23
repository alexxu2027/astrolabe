"""Driving-side answers for a test set, from the five models of scripts/train_folds.py.

Saves data/blurred/drive_side/<dataset>.csv (local only): each model's evidence
for driving on the left, and `logit`, the evidence from the one model that
never trained on the photo's true country. The clue is judged on `logit`. A
country in no training group (too rare for the training photos) was seen by
none of them, so it gets the average of all five.

Usage: uv run python scripts/predict_drive_side.py --dataset {osv5m,im2gps3k}
"""

import argparse

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from astrolabe.datasets import BLURRED, DATASETS, SEALED, Photos, get
from astrolabe.driveside import country_folds, fold_logits, load_fold_models, load_manifest, prepare
from astrolabe.trainset import BIG

K = 5


class TestPhotos(Dataset):
    def __init__(self, ds, h: int, w: int):
        self.photos, self.h, self.w = Photos(ds), h, w
        self.rows = pd.read_csv(ds.sample, dtype={"id": str}, keep_default_na=False)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> torch.Tensor:
        return prepare(self.photos.open(self.rows["id"][i], self.rows["path"][i]), self.h, self.w)


def pick_unseen(logits: np.ndarray, countries, folds: list[list[str]]) -> np.ndarray:
    """Per photo, the answer of the model that skipped its country."""
    skipped = {c: k for k, f in enumerate(folds) for c in f}
    return np.array([row[skipped[c]] if c in skipped else row.mean() for row, c in zip(logits, countries)])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=[*DATASETS, *SEALED])
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    models, cfg = load_fold_models(BIG / "runs", dev, K)
    data = TestPhotos(get(args.dataset), cfg.height, cfg.width)
    out = []
    for x in DataLoader(data, batch_size=48, num_workers=4):
        out.append(fold_logits(models, x, dev))
    logits = torch.cat(out).numpy()
    df = data.rows[["id", "country"]].copy()
    for k in range(K):
        df[f"model_{k}"] = logits[:, k]
    df["logit"] = pick_unseen(logits, df["country"], country_folds(load_manifest(BIG / "manifest"), K))
    f = BLURRED / "drive_side" / f"{args.dataset}.csv"
    f.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(f, index=False)
    print(f"{len(df)} photos -> {f}")


if __name__ == "__main__":
    main()
