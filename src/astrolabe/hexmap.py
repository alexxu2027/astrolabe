"""Probability maps on the H3 hexagon grid.

A HexMap says how likely each hexagon is to contain the photo. It has two parts:

- explicit cells, each with its own probability, built by spreading every
  candidate point from a prior over nearby cells with a Gaussian kernel;
- a small "background" share spread over cells by a Base (evenly over all of
  Earth, or mostly over land), so no place ever has probability zero. Phase 3 fuses maps by multiplying them
  (a log-pool), and a single zero would veto a place outright.

Probabilities always sum to 1: sum(explicit) + background == 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache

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


class Base:
    """How the background share is spread over cells.

    Uniform (land=None): evenly over every cell on Earth. Land: a share
    1 - sea_share evenly over land cells, and sea_share evenly over every
    cell, so a photo taken at sea or on a coast the borders miss still gets
    a little probability. Cells fall into tiers of equal background value.
    """

    def __init__(self, res: int, land: frozenset[str] | None = None, sea_share: float = 0.02):
        self.res, self.land, self.sea_share = res, land, sea_share
        n_all = num_cells(res)
        if land is None:
            self.tiers = [(1.0 / n_all, n_all)]  # (value per cell, number of cells)
        else:
            n_land = len(land)
            self.tiers = [((1 - sea_share) / n_land + sea_share / n_all, n_land), (sea_share / n_all, n_all - n_land)]

    def tier_of(self, cell: str) -> int:
        return 0 if self.land is None or cell in self.land else 1

    def values(self, cells) -> np.ndarray:
        return np.array([self.tiers[self.tier_of(str(c))][0] for c in cells], dtype=float)


@lru_cache(maxsize=None)
def uniform_base(res: int) -> Base:
    return Base(res)


@dataclass
class HexMap:
    res: int
    cells: np.ndarray  # (n,) H3 cell ids (str), sorted by total probability, high to low
    probs: np.ndarray  # (n,) explicit probability of each cell (background share excluded)
    background: float  # total probability spread over cells by `base`
    base: Base | None = None  # None: evenly over all cells on Earth

    def __post_init__(self) -> None:
        if self.base is None:
            self.base = uniform_base(self.res)

    @property
    def per_cell_background(self) -> float:
        """Background per cell; only meaningful for the uniform base."""
        if self.base.land is not None:
            raise ValueError("background differs by cell with a land base; use totals or bg_of")
        return self.background / num_cells(self.res)

    def bg_of(self, cell: str) -> float:
        return self.background * self.base.tiers[self.base.tier_of(cell)][0]

    @cached_property
    def totals(self) -> np.ndarray:
        """Total probability of each explicit cell, background included."""
        return self.probs + self.background * self.base.values(self.cells)

    def _index(self, cell: str) -> int | None:
        hit = np.flatnonzero(self.cells == cell)
        return int(hit[0]) if hit.size else None

    def prob_of_cell(self, cell: str) -> float:
        """Total probability of one cell, background share included."""
        i = self._index(cell)
        return float(self.totals[i]) if i is not None else self.bg_of(cell)

    def prob_at(self, lat: float, lon: float) -> float:
        return self.prob_of_cell(h3.latlng_to_cell(lat, lon, self.res))

    @property
    def top(self) -> tuple[float, float]:
        """Centre of the most likely cell."""
        return _center(str(self.cells[0]))

    @cached_property
    def _blocks(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Every cell on Earth as blocks of equal probability, most likely first.

        Returns (value per cell, cells in block, block id). Explicit cells are
        blocks of one (ids 0..n-1, their order in self.cells); each background
        tier, minus its explicit cells, is one block (id n + tier).
        """
        n = len(self.cells)
        explicit_tiers = np.array([self.base.tier_of(str(c)) for c in self.cells], dtype=int)
        values = list(self.totals)
        counts = [1] * n
        ids = list(range(n))
        for t, (v, count) in enumerate(self.base.tiers):
            left = count - int(np.sum(explicit_tiers == t))
            if left > 0:
                values.append(self.background * v)
                counts.append(left)
                ids.append(n + t)
        values, counts, ids = np.array(values), np.array(counts, dtype=float), np.array(ids)
        order = np.argsort(-values, kind="stable")  # ties: explicit cells first
        return values[order], counts[order], ids[order]

    def _block_pos(self, cell: str) -> int:
        _, _, ids = self._blocks
        i = self._index(cell)
        target = i if i is not None else len(self.cells) + self.base.tier_of(cell)
        return int(np.flatnonzero(ids == target)[0])

    def rank_of(self, lat: float, lon: float) -> float:
        """1-based rank of the cell containing (lat, lon), most likely first.

        A cell outside the explicit set ties with the other background-only
        cells of its tier, so it gets the average rank of that tied block.
        """
        cell = h3.latlng_to_cell(lat, lon, self.res)
        _, counts, _ = self._blocks
        pos = self._block_pos(cell)
        before = float(counts[:pos].sum())
        return before + 1 if counts[pos] == 1 and self._index(cell) is not None else before + (counts[pos] + 1) / 2

    def _cut(self, mass: float) -> tuple[int, float, float]:
        """(block where `mass` is reached, fraction of that block needed, cells used)."""
        values, counts, _ = self._blocks
        cum = np.cumsum(values * counts)
        j = min(int(np.searchsorted(cum, mass - 1e-12)), len(values) - 1)
        before_mass = float(cum[j - 1]) if j else 0.0
        frac = min(1.0, (mass - before_mass) / (values[j] * counts[j])) if values[j] > 0 else 1.0
        if counts[j] == 1:
            frac = 1.0  # an explicit cell is taken whole
        return j, frac, float(counts[:j].sum() + frac * counts[j])

    def region(self, mass: float) -> tuple[float, float]:
        """The smallest set of cells holding `mass` of the probability.

        Cells are taken most likely first. Returns (number of cells, the share
        of the last tied background block that is needed, or 0 if the set
        ends on an explicit cell).
        """
        j, frac, n_cells = self._cut(mass)
        _, counts, _ = self._blocks
        return n_cells, (frac if counts[j] > 1 else 0.0)

    def contains(self, lat: float, lon: float, mass: float) -> float:
        """Probability that (lat, lon) falls in the `mass` region: 1, 0, or a fraction for ties."""
        j, frac, _ = self._cut(mass)
        pos = self._block_pos(h3.latlng_to_cell(lat, lon, self.res))
        if pos < j:
            return 1.0
        return frac if pos == j else 0.0


def from_points(lats, lons, weights, res: int = 3, bandwidth_km: float = 100.0,
                background: float = 0.05, base: Base | None = None) -> HexMap:
    """Build a HexMap from weighted candidate points.

    Each point spreads its weight over the cells near it, in proportion to a
    Gaussian of the distance from the point to each cell's centre (cut off at
    3 bandwidths). Each point's share sums to its weight, so no mass is lost.
    The weights are normalised to sum to 1 - background; the background is
    spread by `base` (default: evenly over every cell on Earth).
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
    if base is not None and base.res != res:
        raise ValueError("base resolution must match the map's")
    base = base or uniform_base(res)
    order = np.argsort(-(probs + background * base.values(cells)), kind="stable")
    return HexMap(res=res, cells=cells[order], probs=probs[order], background=background, base=base)


@lru_cache(maxsize=4096)
def _disk(cell: str, k: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Cells within k steps of `cell`, their unit vectors, and the column of `cell` itself."""
    disk = np.array(sorted(h3.grid_disk(cell, k)))
    centers = np.array([_center(c) for c in disk])
    return disk, _unit_xyz(centers[:, 0], centers[:, 1]), int(np.flatnonzero(disk == cell)[0])
