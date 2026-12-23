"""The driving-side model's data: splits, balancing and the mirror trick.

The danger is a model that learns "this looks like Japan, so left" and never
looks at the traffic. Three things work against that:

- Mirror trick. Half the training photos are flipped left to right and their
  label is swapped, so a country's look says nothing about the answer.
- Side balance. Left and right countries are drawn equally often. Without that,
  spotting a flip (from mirrored text, say) would by itself hint at the answer,
  because most countries drive on the right.
- Held-out countries. Some countries are never trained on, and only they show
  whether the model reads the road.

A model could still combine "I know this country" with "this text is
backwards". Held-out countries are the test for that too.
"""

from __future__ import annotations

import zlib
from pathlib import Path

import h3
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .trainset import drop_near_tests

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_manifest(folder: Path, shards: int | None = None) -> pd.DataFrame:
    """Every training photo, or only those of the first `shards` shards (the first model had 20)."""
    import duckdb

    pattern = (Path(folder) / "*.parquet").as_posix()
    return drop_near_tests(duckdb.sql(f"""
        SELECT id, path, country, latitude, longitude, drives_left
        FROM read_parquet('{pattern}')
        WHERE CAST(shard AS INTEGER) < {shards or 10**6} ORDER BY id
    """).df())


def split(df: pd.DataFrame, held_out: list[str], val_share: float) -> pd.Series:
    """'train', 'val' or 'held_out' per photo.

    Validation takes whole map cells (H3 resolution 4, about 1,800 km2), so
    photos of the same road can't sit on both sides of the split.
    """
    cells = [h3.latlng_to_cell(a, b, 4) for a, b in zip(df["latitude"], df["longitude"])]
    val = np.array([zlib.crc32(c.encode()) % 10_000 < val_share * 10_000 for c in cells])
    out = np.where(val, "val", "train")
    return pd.Series(np.where(df["country"].isin(held_out), "held_out", out), index=df.index)


def country_folds(df: pd.DataFrame, k: int) -> list[list[str]]:
    """Every country in exactly one of k groups, for k models that each skip one group.

    Within each side, the biggest remaining country goes to the group with the
    fewest photos, so the groups end up with similar sizes and side shares.
    """
    out: list[list[str]] = [[] for _ in range(k)]
    for _, g in df.groupby("drives_left"):
        n = g["country"].value_counts()
        load = [0] * k
        for c in sorted(n.index, key=lambda c: (-n[c], c)):
            i = min(range(k), key=lambda j: (load[j], len(out[j]), j))
            out[i].append(c)
            load[i] += int(n[c])
    return [sorted(f) for f in out]


def held_out_countries(df: pd.DataFrame, cfg) -> list[str]:
    """The countries a run never trains on: its list, or its fold if it has one."""
    if cfg.get("fold") is None:
        return list(cfg.held_out)
    return country_folds(df, cfg.folds)[cfg.fold]


def by_country(df: pd.DataFrame, ok: np.ndarray) -> dict:
    """Mean over countries within each side, then over the sides, so guessing scores 50%."""
    acc = pd.Series(ok, index=df.index).groupby(df["country"]).mean()
    left = df.groupby("country")["drives_left"].first()[acc.index]
    rng = np.random.default_rng(0)
    a, b = acc[left].to_numpy(), acc[~left].to_numpy()
    boot = [(rng.choice(a, len(a)).mean() + rng.choice(b, len(b)).mean()) / 2 for _ in range(4000)]
    return {"accuracy": float((a.mean() + b.mean()) / 2), "range95": np.percentile(boot, [2.5, 97.5]).tolist(),
            "left_countries": float(a.mean()), "right_countries": float(b.mean()),
            "by_country": acc.round(3).to_dict(), "photos": len(df)}


def weights(df: pd.DataFrame) -> np.ndarray:
    """Drawing weights: each side equally often, countries within a side by the square root of their size."""
    n = df.groupby("country")["id"].transform("size")
    w = 1.0 / np.sqrt(n)
    return (w / w.groupby(df["drives_left"]).transform("sum") / 2).to_numpy()


class DriveSide(Dataset):
    """Photos as uint8 (3, h, w) with label 1 for driving on the left."""

    def __init__(self, df: pd.DataFrame, root: Path, height: int, width: int, train: bool, mirror: bool = True):
        self.paths = df["path"].tolist()
        self.left = df["drives_left"].to_numpy(np.float32)
        self.root, self.h, self.w, self.train = str(root), height, width, train
        self.mirror = mirror

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        import cv2

        cv2.setNumThreads(0)
        im = cv2.imread(f"{self.root}/{self.paths[i]}")
        if im is None:
            raise FileNotFoundError(self.paths[i])
        im, y = im[:, :, ::-1], self.left[i]
        if self.train:
            # torch's generator is reseeded for every worker and epoch; numpy's is not.
            r = torch.rand(8).numpy()
            h, w = im.shape[:2]
            ch, cw = int(h * (1 - 0.2 * r[0])), int(w * (1 - 0.15 * r[1]))
            top, left = int((h - ch) * r[2]), int((w - cw) * r[3])
            im = im[top:top + ch, left:left + cw]
        im = cv2.resize(im, (self.w, self.h), interpolation=cv2.INTER_AREA)
        if self.train:
            im = np.clip(im.astype(np.float32) * (0.7 + 0.6 * r[4]) + 40 * (r[5] - 0.5), 0, 255).astype(np.uint8)
            if r[6] < 0.3:  # dashcams print text along the bottom; don't let the model lean on it
                im[int(0.9 * self.h):] = 0
            if self.mirror and r[7] < 0.5:
                im, y = im[:, ::-1], 1 - y
        return torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1))), np.float32(y)


def to_input(x: torch.Tensor, device) -> torch.Tensor:
    mean = torch.as_tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.as_tensor(STD, device=device).view(1, 3, 1, 1)
    x = x.to(device, non_blocking=True).float().div_(255)
    return ((x - mean) / std).contiguous(memory_format=torch.channels_last)


def left_logit(model, x: torch.Tensor) -> torch.Tensor:
    """Evidence for driving on the left. A photo and its mirror image always get opposite answers."""
    return (model(x) - model(x.flip(3))).squeeze(1) / 2


def grad_cam(model, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Evidence per photo, and a heatmap (n, rows, columns) of what pushed the answer it gave.

    Grad-CAM on a timm ConvNeXt's last feature layer, for the side the model
    chose. The evidence compares the photo with its mirror image, so both
    passes count: the mirrored pass's heatmap is flipped back and added.
    """
    def one(inp, sign):
        feat = model.forward_features(inp)
        feat.retain_grad()
        out = model.forward_head(feat).squeeze(1)
        (out * sign).sum().backward()
        cam = (feat.grad.mean((2, 3), keepdim=True) * feat).sum(1).relu()
        model.zero_grad(set_to_none=True)
        return cam.detach()

    with torch.no_grad():
        base = left_logit(model, x).float()
    sign = torch.where(base > 0, 1.0, -1.0)
    with torch.enable_grad():
        cam = one(x, sign) + one(x.flip(3), -sign).flip(2)
    return base, cam


def prepare(im, height: int, width: int) -> torch.Tensor:
    """A photo with its faces blurred, as the models expect it: uint8 (3, height, width)."""
    import cv2

    cv2.setNumThreads(0)
    im = np.asarray(im)
    # Training photos were shrunk to 320 px first; do the same, so both have the same sharpness.
    s = 320 / min(im.shape[:2])
    if s < 1:
        im = cv2.resize(im, (round(im.shape[1] * s), round(im.shape[0] * s)), interpolation=cv2.INTER_AREA)
    im = cv2.resize(im, (width, height), interpolation=cv2.INTER_AREA)
    return torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1)))


def load_fold_models(folder: Path, device: str, k: int = 5) -> tuple[list, object]:
    """The five models of scripts/train_folds.py and their settings."""
    import timm
    from omegaconf import OmegaConf

    models = []
    for i in range(k):
        ck = torch.load(Path(folder) / f"drive_side_f{i}" / "last.pt", map_location="cpu", weights_only=True)
        cfg = OmegaConf.create(ck["cfg"])
        assert cfg.fold == i and cfg.folds == k
        m = timm.create_model(cfg.model, pretrained=False, num_classes=1)
        m.load_state_dict(ck["model"])
        models.append(m.to(device, memory_format=torch.channels_last).eval())
    return models, cfg


@torch.no_grad()
def fold_logits(models, x: torch.Tensor, device: str) -> torch.Tensor:
    """Each model's evidence for driving on the left: (photos, models)."""
    x = to_input(x, device)
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        return torch.stack([left_logit(m, x).float() for m in models], 1).cpu()


class LiveDriveSide:
    """Driving side for a new photo, whose country nobody knows: the average of the five models.

    The published scores use only the model that never trained on a photo's country. A live photo can't be treated
    that way, so its average has its own temperature (results/drive_side_live.json, from scripts/score_drive_side_live.py).
    Without that file this refuses to run, so an unmeasured confidence is never shown.
    """

    def __init__(self, folder: Path, settings: Path, device: str | None = None):
        import json

        self.temperature = float(json.loads(Path(settings).read_text(encoding="utf-8"))["temperature"])
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.models, self.cfg = load_fold_models(folder, self.device)

    def __call__(self, photos: list, codes) -> list[dict]:
        """One clue per photo, ready for the map. Blur faces before calling it."""
        from .sources import side_clue

        x = torch.stack([prepare(im, self.cfg.height, self.cfg.width) for im in photos])
        return [side_clue(float(z), self.temperature, codes) for z in fold_logits(self.models, x, self.device).mean(1)]
