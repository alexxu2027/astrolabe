"""Three square views of a photo, so the models see all of it and not only its middle (docs/plan_views.md)."""

from __future__ import annotations

import numpy as np
from PIL import Image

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
