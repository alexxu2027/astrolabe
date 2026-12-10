"""Probability maps on the H3 hexagon grid.

A HexMap says how likely each hexagon is to contain the photo. It has two parts:

- explicit cells, each with its own probability, built by spreading every
  candidate point from a prior over nearby cells with a Gaussian kernel;
- a small "background" share spread evenly over every cell on Earth, so no
  place ever has probability zero. Phase 3 fuses maps by multiplying them
  (a log-pool), and a single zero would veto a place outright.

Probabilities always sum to 1: sum(explicit) + background == 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import h3
import numpy as np

from .geo import EARTH_RADIUS_KM


@lru_cache(maxsize=None)
def _center(cell: str) -> tuple[float, float]:
    return h3.cell_to_latlng(cell)


def num_cells(res: int) -> int:
    return h3.get_num_cells(res)


def cell_area_km2(res: int) -> float:
    return h3.average_hexagon_area(res, unit="km^2")


def _unit_xyz(lat, lon) -> np.ndarray:
    lat, lon = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


@dataclass
class HexMap:
    res: int
    cells: np.ndarray  # (n,) H3 cell ids (str), sorted by probability, high to low
    probs: np.ndarray  # (n,) explicit probability of each cell (background share excluded)
    background: float  # total probability spread evenly over all cells on Earth

    @property
    def per_cell_background(self) -> float:
        return self.background / num_cells(self.res)

    def prob_of_cell(self, cell: str) -> float:
        """Total probability of one cell, background share included."""
        hit = np.flatnonzero(self.cells == cell)
        explicit = float(self.probs[hit[0]]) if hit.size else 0.0
        return explicit + self.per_cell_background

    def prob_at(self, lat: float, lon: float) -> float:
        return self.prob_of_cell(h3.latlng_to_cell(lat, lon, self.res))

    @property
    def top(self) -> tuple[float, float]:
        """Centre of the most likely cell."""
        return _center(str(self.cells[0]))

    def rank_of(self, lat: float, lon: float) -> float:
        """1-based rank of the cell containing (lat, lon), most likely first.

        A cell outside the explicit set ties with every other background-only
        cell, so it gets the average rank of that tied block.
        """
        cell = h3.latlng_to_cell(lat, lon, self.res)
        hit = np.flatnonzero(self.cells == cell)
        if hit.size:
            return float(hit[0] + 1)
        n, total = len(self.cells), num_cells(self.res)
        return n + (total - n + 1) / 2

    def region(self, mass: float) -> tuple[float, float]:
        """The smallest set of cells holding `mass` of the probability.

        Returns (number of cells, the probability that a background-only cell
        is in the set). Cells are taken most likely first; background-only
        cells all tie, so if the set reaches into them, only part of that tied
        block is needed and the second number is that fraction.
        """
        bg = self.per_cell_background
        cum = np.cumsum(self.probs + bg)
        k = int(np.searchsorted(cum, mass - 1e-12)) + 1
        if k <= len(self.cells):
            return float(k), 0.0
        n, total = len(self.cells), num_cells(self.res)
        reached = float(cum[-1]) if n else 0.0
        extra = min(total - n, (mass - reached) / bg) if bg > 0 else total - n
        return n + extra, extra / (total - n)

    def contains(self, lat: float, lon: float, mass: float) -> float:
        """Probability that (lat, lon) falls in the `mass` region: 1, 0, or a fraction for ties."""
        k, bg_frac = self.region(mass)
        cell = h3.latlng_to_cell(lat, lon, self.res)
        hit = np.flatnonzero(self.cells == cell)
        if hit.size:
            return 1.0 if hit[0] < k else 0.0
        return bg_frac


def from_points(lats, lons, weights, res: int = 3, bandwidth_km: float = 100.0,
                background: float = 0.05) -> HexMap:
    """Build a HexMap from weighted candidate points.

    Each point spreads its weight over the cells near it, in proportion to a
    Gaussian of the distance from the point to each cell's centre (cut off at
    3 bandwidths). Each point's share sums to its weight, so no mass is lost.
    The weights are normalised to sum to 1 - background.
    """
    lats, lons = np.asarray(lats, float), np.asarray(lons, float)
    w = np.asarray(weights, float)
    if not (lats.shape == lons.shape == w.shape) or lats.size == 0:
        raise ValueError("need matching, non-empty lats, lons and weights")
    if np.any(w < 0) or w.sum() <= 0:
        raise ValueError("weights must be non-negative and not all zero")
    if not 0.0 <= background < 1.0:
        raise ValueError("background must be in [0, 1)")
    w = w / w.sum()

    spacing_km = np.sqrt(3) * h3.average_hexagon_edge_length(res, unit="km")
    k = int(np.ceil(3 * bandwidth_km / spacing_km)) + 1

    own = np.array([h3.latlng_to_cell(a, b, res) for a, b in zip(lats, lons)])
    uniq, inv = np.unique(own, return_inverse=True)
    xyz = _unit_xyz(lats, lons)
    out_cells, out_mass = [], []
    # One block per occupied cell keeps memory small: the points in that cell
    # against the disk of cells around it.
    for j, c in enumerate(uniq):
        idx = np.flatnonzero(inv == j)
        disk, disk_xyz, self_col = _disk(str(c), k)
        d_km = EARTH_RADIUS_KM * np.arccos(np.clip(xyz[idx] @ disk_xyz.T, -1.0, 1.0))
        kern = np.where(d_km <= 3 * bandwidth_km, np.exp(-0.5 * (d_km / bandwidth_km) ** 2), 0.0)
        kern[:, self_col] += 1e-12  # a point always counts for its own cell, even with a tiny bandwidth
        kern /= kern.sum(axis=1, keepdims=True)
        out_cells.append(disk)
        out_mass.append(w[idx] @ kern)

    cells, where = np.unique(np.concatenate(out_cells), return_inverse=True)
    probs = np.zeros(len(cells))
    np.add.at(probs, where, np.concatenate(out_mass))
    probs *= 1.0 - background
    keep = probs > 1e-15
    cells, probs = cells[keep], probs[keep]
    order = np.argsort(-probs, kind="stable")
    return HexMap(res=res, cells=cells[order], probs=probs[order], background=background)


@lru_cache(maxsize=4096)
def _disk(cell: str, k: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Cells within k steps of `cell`, their unit vectors, and the column of `cell` itself."""
    disk = np.array(sorted(h3.grid_disk(cell, k)))
    centers = np.array([_center(c) for c in disk])
    return disk, _unit_xyz(centers[:, 0], centers[:, 1]), int(np.flatnonzero(disk == cell)[0])
