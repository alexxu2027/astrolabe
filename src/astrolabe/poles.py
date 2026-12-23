"""Utility poles as a clue: cut-outs, the off-pole control, groups of photographers, and the clue itself.

A small network sees only a cut-out of a pole and says which countries it fits.
The danger is that it reads the sky, trees and camera around the pole instead.
So a second network learns the same way from a cut-out of the same size and
height, from the same photo, moved sideways off every pole. The plan and the
bar are in docs/plan_poles.md.
"""

from __future__ import annotations

import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .trainset import BIG, drop_near_tests

CERTAIN = 0.35  # the detector's certainty that passed the object trial
TALL = 96  # px in a photo 512 px high; shorter poles show no detail
MARGIN = 0.10  # added on each side, as a share of the box
FOLDS = 5
MIN_PHOTOS = 20  # a country needs this many photos with a pole to be an answer
MIN_SEEN = 5  # and this many in what one model trained on, or that model says nothing about it
PER_PHOTO = 3  # at most this many poles of a photo count, the surest first


def fold_of(photographer: str) -> int:
    """The one model that never sees this photographer. Works for people outside the training photos too."""
    return zlib.crc32(str(photographer).encode()) % FOLDS


def widen(box, width: float, height: float) -> tuple[float, float, float, float]:
    x0, y0, x1, y1 = box
    dx, dy = MARGIN * (x1 - x0), MARGIN * (y1 - y0)
    return max(0.0, x0 - dx), max(0.0, y0 - dy), min(float(width), x1 + dx), min(float(height), y1 + dy)


def beside(box, poles: np.ndarray, width: float, seed: int) -> tuple[float, float, float, float] | None:
    """A box of the same size at the same height that touches no pole, or None if there is no room.

    `poles` are all boxes in the photo, the doubtful ones too. The place is drawn evenly from what is free.
    """
    x0, y0, x1, y1 = box
    w = x1 - x0
    poles = np.asarray(poles, float).reshape(-1, 4)
    near = poles[(poles[:, 3] > y0) & (poles[:, 1] < y1)]
    free, at = [], 0.0  # stretches where the left edge may go
    for a, b in sorted((p[0] - w, p[2]) for p in near):
        if a > at:
            free.append((at, a))
        at = max(at, b)
    if width - w > at:
        free.append((at, width - w))
    if not free:
        return None
    size = np.array([b - a for a, b in free])
    r = np.random.default_rng(seed).random() * size.sum()
    k = min(int(np.searchsorted(np.cumsum(size), r)), len(size) - 1)
    left = free[k][0] + r - (np.cumsum(size)[k] - size[k])
    return left, y0, left + w, y1


def cut_boxes(boxes: pd.DataFrame) -> pd.DataFrame:
    """The poles to use, widened (x0..y1), with the off-pole box of the same size (c0..c3, empty if no room)."""
    use = boxes[(boxes["score"] >= CERTAIN) & (boxes["y1"] - boxes["y0"] >= TALL)]
    use = use.sort_values(["id", "score", "x0"], ascending=[True, False, True])
    use = use[use.groupby("id").cumcount() < PER_PHOTO]
    corners = {i: g for i, g in zip(*_grouped(boxes))}
    rows = []
    for i, score, width, height, *b in use[["id", "score", "width", "height", "x0", "y0", "x1", "y1"]].itertuples(index=False):
        box = widen(b, width, height)
        off = beside(box, corners[i], width, zlib.crc32(f"{i} {b[0]}".encode()))
        rows.append((i, score, *box, *(off or [np.nan] * 4)))
    return pd.DataFrame(rows, columns=["id", "score", "x0", "y0", "x1", "y1", "c0", "c1", "c2", "c3"])


def _grouped(boxes: pd.DataFrame):
    b = boxes.sort_values("id", kind="stable")
    ids, start = np.unique(b["id"].to_numpy(dtype=str), return_index=True)
    return ids, np.split(b[["x0", "y0", "x1", "y1"]].to_numpy(float), start[1:])


def load_cuts(shards: int = 6) -> pd.DataFrame:
    """Every training cut-out, with its photo's country, photographer and fold. None is near a road test photo."""
    import duckdb

    names = [f"{s:02d}" for s in range(shards)]
    boxes = pd.concat([pd.read_parquet(BIG / "poles" / f"{s}.parquet") for s in names], ignore_index=True)
    photos = pd.concat([pd.read_parquet(BIG / "train512" / f"{s}.parquet").assign(shard=s) for s in names], ignore_index=True)
    photos = duckdb.sql(f"""
        SELECT p.id, p.shard, p.country, l.latitude, l.longitude, l.creator_username AS who
        FROM photos p JOIN read_parquet('{(BIG / "osv5m_train" / "labels.parquet").as_posix()}') l USING (id) ORDER BY id
    """).df()
    photos = drop_near_tests(photos[photos["who"].fillna("") != ""])
    photos["fold"] = photos["who"].map(fold_of)
    d = cut_boxes(boxes).merge(photos, on="id", validate="many_to_one")
    n = d.groupby("country")["id"].nunique()
    return d[d["country"].isin(n[n >= MIN_PHOTOS].index)].sort_values(["id", "x0"]).reset_index(drop=True)


def letterbox(im: np.ndarray, h: int, w: int) -> np.ndarray:
    """Fit inside (h, w) without changing the shape, on a grey field."""
    import cv2

    s = min(h / im.shape[0], w / im.shape[1])
    a, b = max(1, round(im.shape[0] * s)), max(1, round(im.shape[1] * s))
    out = np.full((h, w, 3), 124, np.uint8)
    top, left = (h - a) // 2, (w - b) // 2
    out[top:top + a, left:left + b] = cv2.resize(im, (b, a), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
    return out


def cut(photo: np.ndarray, box, h: int, w: int) -> np.ndarray:
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    return letterbox(photo[y0:max(y1, y0 + 1), x0:max(x1, x0 + 1)], h, w)


class Cuts(Dataset):
    """Cut-outs as uint8 (3, h, w) with the number of their country."""

    def __init__(self, df: pd.DataFrame, codes: list[str], height: int, width: int, train: bool, control: bool):
        self.files = [str(Path(BIG) / "train512" / s / f"{i}.jpg") for s, i in zip(df["shard"], df["id"])]
        self.boxes = df[["c0", "c1", "c2", "c3"] if control else ["x0", "y0", "x1", "y1"]].to_numpy(float)
        self.y = df["country"].map({c: k for k, c in enumerate(codes)}).to_numpy(int)
        self.h, self.w, self.train = height, width, train

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int):
        import cv2

        cv2.setNumThreads(0)
        im = cv2.imread(self.files[i])
        if im is None:
            raise FileNotFoundError(self.files[i])
        im, box = im[:, :, ::-1], self.boxes[i]
        if self.train:
            # torch's generator is reseeded for every worker and epoch; numpy's is not.
            r = torch.rand(7).numpy()
            w, h = box[2] - box[0], box[3] - box[1]
            box = box + np.array([w * r[0], h * r[1], -w * r[2], -h * r[3]]) * 0.08
        im = cut(im, box, self.h, self.w)
        if self.train:
            im = np.clip(im.astype(np.float32) * (0.7 + 0.6 * r[4]) + 40 * (r[5] - 0.5), 0, 255).astype(np.uint8)
            if r[6] < 0.5:
                im = im[:, ::-1]
        return torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1))), int(self.y[i])


def log_ratio(logits: np.ndarray, seen: np.ndarray, temperature: float) -> np.ndarray:
    """How much better each country explains the cut-out than an average country does, as a log.

    The network's shares are divided by how common each country was in training
    (`seen`, counts), so common countries get no head start. A country the
    model hardly saw gets 0: the cut-out says nothing about it.
    """
    known = np.asarray(seen) >= MIN_SEEN
    out = np.zeros(np.shape(logits), float)
    z = np.asarray(logits, float)[:, known] / temperature
    z -= np.logaddexp.reduce(z, axis=1, keepdims=True)
    prior = np.asarray(seen, float)[known]
    out[:, known] = z - np.log(prior / prior.sum())
    return out


def per_photo(ids, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean over a photo's poles. They stand on the same street, so they count as one witness, not several."""
    names, k = np.unique(np.asarray(ids, dtype=str), return_inverse=True)
    out = np.zeros((len(names), values.shape[1]))
    np.add.at(out, k, values)
    return names, out / np.bincount(k)[:, None]


def answers_for(ids: list[str], parts: list[tuple]) -> pd.DataFrame:
    """One row per photo, poles or not: how many poles were used, then a column per country.

    `parts` has (photo of each cut-out, log ratios, countries) for each model.
    """
    found = []
    for who, values, codes in parts:
        names, v = per_photo(who, values)
        n = pd.Series(who).value_counts()
        found.append(pd.DataFrame(v, columns=list(codes)).assign(id=names, poles=n[names].to_numpy()))
    if not found:
        return pd.DataFrame({"id": ids, "poles": 0})
    t = pd.concat(found, ignore_index=True).set_index("id")
    if t.index.has_duplicates:
        raise ValueError("a photo was answered by two models")
    t = t.reindex(ids).fillna(0.0).astype({"poles": int})
    return t[["poles", *sorted(c for c in t.columns if c != "poles")]].rename_axis("id").reset_index()
