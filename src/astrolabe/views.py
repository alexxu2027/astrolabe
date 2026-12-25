"""Three square views of a photo, so the models see all of it and not only its middle.

In use for clearly everyday photos since 2026-12-25 (docs/plan_views_everyday.md); every other photo keeps the middle square.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .datasets import BLURRED

EVERYDAY_BELOW = 0.1  # the road-photo switch under this: clearly an everyday photo (docs/plan_views_everyday.md)


def views(im: Image.Image) -> list[Image.Image]:
    """The middle square, then the squares at the two ends: left and right, or top and bottom."""
    w, h = im.size
    s = min(w, h)
    spots = [((w - s) // 2, (h - s) // 2), (0, 0), (w - s, h - s)]
    return [im.crop((x, y, x + s, y + s)) for x, y in spots]


def cropped_away(size: tuple[int, int]) -> float:
    """The share of the photo outside its middle square."""
    return 1 - min(size) / max(size)


def average(cands: list[tuple]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Several (lats, lons, weights) of one model as one: the average of their probabilities."""
    lats, lons, w = (np.concatenate([np.asarray(c[k], float) for c in cands]) for k in range(3))
    return lats, lons, w / len(cands)


def saved(name: str, model: str, want: list[str], root: Path = BLURRED) -> dict[str, dict[str, np.ndarray]]:
    """What scripts/view_candidates.py kept for these photos: photo id -> the model's arrays, one row per view."""
    out, need = {}, set(want)
    for folder in ("views", "views_test"):
        f = root / folder / f"{model}_{name}.npz"
        if not f.exists():
            continue
        with np.load(f, allow_pickle=False) as z:
            got = {k: z[k] for k in z.files}
        for i, photo in enumerate(got.pop("ids").tolist()):
            if photo in need:
                out[photo] = {k: v[i, :3].copy() for k, v in got.items()}  # PLONK's rows 3 and 4 are extra middle draws
    if need - set(out):
        raise ValueError(f"{model}, {name}: {len(need - set(out))} everyday photos have no three views; run scripts/view_candidates.py")
    return out


def whole_inputs(name: str, want: list[str], prior) -> dict[str, tuple[dict, np.ndarray]]:
    """photo id -> (every map model's places over the three views, StreetCLIP's country chances averaged over them)."""
    from .sources import MAP_SOURCES

    if not len(want):
        return {}
    maps = {n: saved(name, n, want) for n in MAP_SOURCES}
    emb = saved(name, "streetclip", want)
    chances = prior.country_probs(np.concatenate([emb[i]["emb"] for i in want])).reshape(len(want), 3, -1).mean(1)
    return {i: ({n: average([tuple(maps[n][i][k][v] for k in ("lats", "lons", "weights")) for v in range(3)]) for n in MAP_SOURCES}, c)
            for i, c in zip(want, chances, strict=True)}
