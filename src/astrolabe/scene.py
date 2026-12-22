"""The scene model's data: climate, land cover, soil and distance to the sea, read from the landscape.

OSV-5M gives every photo these labels, looked up on world maps from its
position. They describe the area, not what is in view, so they are noisy: a
photo of a petrol station in a rainforest climate still says rainforest. The
question is whether the model reads the landscape or just recognises the
country, so whole countries are kept out of training, as for driving side.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .driveside import DriveSide
from .trainset import drop_near_tests

KINDS = {"climate": 31, "land_cover": 12, "soil": 15}  # codes run from 0; 0 means "no data" on the source map
SEA = "sea"
OUTPUTS = sum(KINDS.values()) + 1


def load_scenes(folder: Path) -> pd.DataFrame:
    import duckdb

    return drop_near_tests(duckdb.sql(f"""
        SELECT id, path, country, latitude, longitude, drives_left, climate, land_cover, soil, dist_sea
        FROM read_parquet('{(Path(folder) / "*.parquet").as_posix()}') ORDER BY id
    """).df())


def targets(df: pd.DataFrame, usable: dict[str, list[int]]) -> np.ndarray:
    """(n, 4): a code per kind, -1 where there is none to learn from, then log10 of the distance to the sea."""
    cols = [df[k].where(df[k].isin(usable[k]), -1).to_numpy(np.float32) for k in KINDS]
    return np.stack([*cols, np.log10(df["dist_sea"].to_numpy(np.float32) + 0.01)], axis=1).astype(np.float32)


def usable_codes(train: pd.DataFrame, min_photos: int) -> dict[str, list[int]]:
    """Codes with enough training photos. Decided on training photos only."""
    out = {}
    for k in KINDS:
        n = train[k].value_counts()
        out[k] = sorted(int(c) for c in n.index[n >= min_photos] if c != 0)
    return out


def country_weights(df: pd.DataFrame) -> np.ndarray:
    """Drawing weights: countries by the square root of their size, so big ones don't drown the rest."""
    return (1.0 / np.sqrt(df.groupby("country")["id"].transform("size"))).to_numpy()


class Scenes(DriveSide):
    """The same photos and small changes as for driving side. Mirroring is harmless here: labels stay as they are."""

    def __init__(self, df: pd.DataFrame, root: Path, height: int, width: int, train: bool, usable: dict):
        super().__init__(df, root, height, width, train)
        self.y = torch.from_numpy(targets(df, usable))

    def __getitem__(self, i: int):
        return super().__getitem__(i)[0], self.y[i]


def parts(out: torch.Tensor) -> dict[str, torch.Tensor]:
    """The network's output cut up by kind."""
    cut = torch.split(out, [*KINDS.values(), 1], dim=1)
    return dict(zip([*KINDS, SEA], cut))


def scene_loss(out: torch.Tensor, y: torch.Tensor, smoothing: float) -> torch.Tensor:
    p, total = parts(out.float()), 0.0
    for j, k in enumerate(KINDS):
        t = y[:, j].long()
        if (t >= 0).any():
            total = total + F.cross_entropy(p[k], t, ignore_index=-1, label_smoothing=smoothing)
    return total + F.smooth_l1_loss(p[SEA].squeeze(1), y[:, -1])


def score(out: np.ndarray, y: np.ndarray, usable: dict[str, list[int]], common: dict[str, int]) -> dict:
    """Per kind: share right, the same averaged over codes (so rare ones count), and what always guessing the commonest gets."""
    res, at = {}, 0
    for j, (k, n) in enumerate(KINDS.items()):
        s, t = out[:, at:at + n], y[:, j].astype(int)
        at += n
        have = t >= 0
        allowed = np.full(n, -np.inf)
        allowed[usable[k]] = 0
        guess, t = (s[have] + allowed).argmax(1), t[have]
        ok = guess == t
        by = pd.Series(ok).groupby(t).agg(["mean", "size"])
        by = by[by["size"] >= 30]
        res[k] = {"accuracy": float(ok.mean()), "per_code": float(by["mean"].mean()), "codes": len(by),
                  "commonest": float((t == common[k]).mean()), "photos": int(have.sum())}
    err = np.abs(out[:, -1] - y[:, -1])
    res[SEA] = {"median_error_log10": float(np.median(err)),
                "guessing_the_middle": float(np.median(np.abs(y[:, -1] - np.median(y[:, -1]))))}
    return res
