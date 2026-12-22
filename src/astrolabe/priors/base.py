"""The one interface every image prior implements.

A prior takes images and returns, for each image, a set of candidate places
with weights. Coordinates are always degrees (lat, lon). Later phases pool
these candidates onto the hexagon grid; the top candidate is the point guess.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from PIL import Image


@dataclass
class PriorOutput:
    lats: np.ndarray  # (k,) degrees
    lons: np.ndarray  # (k,) degrees
    weights: np.ndarray  # (k,) non-negative, sorted high to low

    def __post_init__(self) -> None:
        if not (len(self.lats) == len(self.lons) == len(self.weights)):
            raise ValueError("lats, lons and weights must be the same length")
        if len(self.lats) == 0:
            raise ValueError("a prior must return at least one candidate")

    @property
    def top(self) -> tuple[float, float]:
        i = int(np.argmax(self.weights))
        return float(self.lats[i]), float(self.lons[i])


class Prior(Protocol):
    name: str

    def predict(self, images: Sequence[Image.Image]) -> list[PriorOutput]:
        ...
