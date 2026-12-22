"""Driving-side answers for a test set, from the five models of scripts/train_folds.py.

Saves data/blurred/drive_side/<dataset>.csv (local only): each model's evidence
for driving on the left, and `logit`, the evidence from the one model that
never trained on the photo's true country. The clue is judged on `logit`. A
country in no training group (too rare for the training photos) was seen by
none of them, so it gets the average of all five.

Usage: uv run python scripts/predict_drive_side.py --dataset {osv5m,im2gps3k}
"""

import argparse

import cv2
import numpy as np
import pandas as pd
import timm
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Dataset

from astrolabe.datasets import BLURRED, DATASETS, Photos, get
from astrolabe.driveside import country_folds, left_logit, load_manifest, to_input
from astrolabe.trainset import BIG

K = 5


class TestPhotos(Dataset):
    def __init__(self, ds, h: int, w: int):
        self.photos, self.h, self.w = Photos(ds), h, w
        self.rows = pd.read_csv(ds.sample, dtype={"id": str}, keep_default_na=False)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int) -> torch.Tensor:
        cv2.setNumThreads(0)
        im = np.asarray(self.photos.open(self.rows["id"][i], self.rows["path"][i]))
        # Training photos were shrunk to 320 px first; do the same, so both have the same sharpness.
        s = 320 / min(im.shape[:2])
        if s < 1:
            im = cv2.resize(im, (round(im.shape[1] * s), round(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
        im = cv2.resize(im, (self.w, self.h), interpolation=cv2.INTER_AREA)
        return torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1)))


def pick_unseen(logits: np.ndarray, countries, folds: list[list[str]]) -> np.ndarray:
    """Per photo, the answer of the model that skipped its country."""
    skipped = {c: k for k, f in enumerate(folds) for c in f}
    return np.array([row[skipped[c]] if c in skipped else row.mean() for row, c in zip(logits, countries)])


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=list(DATASETS))
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    models = []
    for k in range(K):
        ck = torch.load(BIG / "runs" / f"drive_side_f{k}" / "last.pt", map_location="cpu", weights_only=True)
        cfg = OmegaConf.create(ck["cfg"])
        assert cfg.fold == k and cfg.folds == K
        m = timm.create_model(cfg.model, pretrained=False, num_classes=1)
        m.load_state_dict(ck["model"])
        models.append(m.to(dev, memory_format=torch.channels_last).eval())
    data = TestPhotos(get(args.dataset), cfg.height, cfg.width)
    out = []
    for x in DataLoader(data, batch_size=48, num_workers=4):
        x = to_input(x, dev)
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            out.append(torch.stack([left_logit(m, x).float() for m in models], 1).cpu())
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
