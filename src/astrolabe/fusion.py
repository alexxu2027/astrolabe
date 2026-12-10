"""Fusing several probability maps into one, and explaining the result.

Each source (an image model, or a country clue) gives a HexMap. The fused map
is a weighted log-pool:

    log p_fused(cell) = sum_k w_k * log p_k(cell) - log Z

so a source with weight 2 counts twice, weight 0 is ignored, and Z makes the
map sum to 1. The weights need not add up to 1: a total above 1 sharpens the
map, below 1 flattens it. Every source has a background share, so no cell is
ever zero and no single source can veto a place outright.

Doing this on all 41,162 cells per photo would be slow, so a photo is held as
a "stack": one row per cell that any source names explicitly, plus one row per
background tier (land, sea) standing for all the remaining cells of that tier,
which every source rates the same. Rows hold log p_k for each source k, plus
how many cells the row stands for.

Explaining an answer: for any cell, log p_fused splits exactly into one term
per source, w_k * log(p_k(cell) / u(cell)), plus a term that is the same for
every land cell (and another for every sea cell). u is the blind map (the
base's own spread), so p_k / u is "how many times more likely than a blind
guess" that source thinks the cell is; a positive term means the source
argued for the cell, a negative one against.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .hexmap import Base, HexMap


def base_with_tiers(base: Base, values: list[float]) -> Base:
    """A copy of `base` whose tiers have new per-cell values (renormalised to sum to 1 over Earth)."""
    out = Base.__new__(Base)
    out.res, out.land, out.sea_share = base.res, base.land, base.sea_share
    counts = [n for _, n in base.tiers]
    total = sum(v * n for v, n in zip(values, counts))
    out.tiers = [(v / total, n) for v, n in zip(values, counts)]
    return out


@dataclass
class Stack:
    """One photo's sources on a shared set of rows (see the module docstring)."""

    cells: np.ndarray  # (n,) explicit cells (str); rows 0..n-1
    tiers: np.ndarray  # (n,) background tier of each explicit cell
    logp: np.ndarray  # (n + n_tiers, K) log probability per cell, per source
    counts: np.ndarray  # (n + n_tiers,) cells each row stands for
    base: Base

    @property
    def n_explicit(self) -> int:
        return len(self.cells)

    def row_of(self, cell: str) -> int:
        hit = np.flatnonzero(self.cells == cell)
        return int(hit[0]) if hit.size else self.n_explicit + self.base.tier_of(cell)


def stack(maps: list[HexMap]) -> Stack:
    """Put several maps (same resolution and base) on one set of rows."""
    base = maps[0].base
    if any(m.res != maps[0].res or m.base is not base for m in maps):
        raise ValueError("maps must share resolution and base")
    cells = np.unique(np.concatenate([m.cells for m in maps]))
    tiers = np.array([base.tier_of(str(c)) for c in cells], dtype=int)
    n, n_t = len(cells), len(base.tiers)
    logp = np.empty((n + n_t, len(maps)))
    tier_vals = np.array([v for v, _ in base.tiers])
    for k, m in enumerate(maps):
        p = m.background * tier_vals[tiers]
        pos = np.searchsorted(cells, m.cells)
        np.add.at(p, pos, m.probs)
        logp[:n, k] = np.log(p)
        logp[n:, k] = np.log(m.background * tier_vals)
    counts = np.concatenate([np.ones(n), [c - np.sum(tiers == t) for t, (_, c) in enumerate(base.tiers)]])
    return Stack(cells=cells, tiers=tiers, logp=logp, counts=counts.astype(float), base=base)


def fuse(st: Stack, weights) -> HexMap:
    """The weighted log-pool of a stack's sources, as a HexMap."""
    w = np.asarray(weights, float)
    s = st.logp @ w
    s_max = s.max()
    unnorm = np.exp(s - s_max)
    z = float(unnorm @ st.counts)
    p = unnorm / z  # per-cell probability of each row
    n = st.n_explicit
    tier_p = p[n:]
    # The fused background tiers keep the right ratio between land and sea cells.
    fbase = base_with_tiers(st.base, list(tier_p))
    background = float(tier_p[0] / fbase.tiers[0][0])
    bg = background * np.array([fbase.tiers[t][0] for t in st.tiers])
    probs = np.maximum(p[:n] - bg, 0.0)
    # Cells no weighted source lifts above its background are background cells:
    # dropping them keeps ties (ranks, regions) the same as in the source maps.
    keep = probs > 1e-9 * bg
    order = np.argsort(-p[:n][keep], kind="stable")
    return HexMap(res=st.base.res, cells=st.cells[keep][order], probs=probs[keep][order], background=background,
                  base=fbase)


def explain(st: Stack, weights, cell: str) -> np.ndarray:
    """Each source's push for `cell`: w_k * log(p_k(cell) / u(cell)). Positive = for, negative = against.

    u is the blind map: the base's own spread (even over Earth, or mostly over
    land). So p_k / u is "how many times more likely than a blind guess",
    and a source that never named the cell argues against it.
    """
    row = st.row_of(cell)
    u = st.base.tiers[st.base.tier_of(cell)][0]
    return np.asarray(weights, float) * (st.logp[row] - np.log(u))


class Pool:
    """Many stacks in one set of arrays, for fast weight tuning.

    The log score of the true cell under weights w is concave in w (a linear
    term minus a log-sum-exp), so the best weights are a unique optimum and
    L-BFGS finds it reliably.
    """

    def __init__(self, stacks: list[Stack], true_rows: list[int], image_weights=None):
        self.logp = np.concatenate([s.logp for s in stacks])
        self.log_counts = np.log(np.concatenate([s.counts for s in stacks]))
        sizes = np.array([len(s.counts) for s in stacks])
        self.starts = np.concatenate([[0], np.cumsum(sizes)[:-1]])
        self.seg = np.repeat(np.arange(len(stacks)), sizes)
        self.true = self.starts + np.asarray(true_rows)
        a = np.ones(len(stacks)) if image_weights is None else np.asarray(image_weights, float)
        self.a = a / a.sum()

    def log_scores(self, w) -> np.ndarray:
        """Log probability of the true cell, per photo."""
        s = self.logp @ np.asarray(w, float)
        x = s + self.log_counts
        m = np.maximum.reduceat(x, self.starts)
        lse = m + np.log(np.add.reduceat(np.exp(x - m[self.seg]), self.starts))
        return s[self.true] - lse

    def objective(self, w) -> tuple[float, np.ndarray]:
        """Minus the weighted mean log score, and its gradient."""
        s = self.logp @ w
        x = s + self.log_counts
        m = np.maximum.reduceat(x, self.starts)
        e = np.exp(x - m[self.seg])
        z = np.add.reduceat(e, self.starts)
        lse = m + np.log(z)
        q = e / z[self.seg]  # each row's share of its photo's probability
        expected = np.add.reduceat(q[:, None] * self.logp, self.starts)
        grad = self.a @ (self.logp[self.true] - expected)
        return -float(self.a @ (s[self.true] - lse)), -grad

    def fit(self, k: int | None = None, upper: float = 5.0, mask=None) -> np.ndarray:
        """Best non-negative weights. `mask` (bool per source) fixes the others at 0."""
        from scipy.optimize import minimize

        k = k or self.logp.shape[1]
        mask = np.ones(k, bool) if mask is None else np.asarray(mask, bool)
        bounds = [(0.0, upper) if on else (0.0, 0.0) for on in mask]
        w0 = np.where(mask, 1.0 / mask.sum(), 0.0)
        res = minimize(self.objective, w0, jac=True, method="L-BFGS-B", bounds=bounds)
        return res.x


def country_map(probs: dict[str, float], country_cells: dict[str, set[str]], background: float,
                base: Base) -> HexMap:
    """A map from a country clue: each country's probability spread evenly over its cells.

    A cell shared by two countries (on a border) gets a share from each.
    Countries with no cells are dropped and the rest renormalised.
    """
    mass: dict[str, float] = {}
    total = 0.0
    for code, p in probs.items():
        cells = country_cells.get(code)
        if not cells or p <= 0:
            continue
        total += p
        share = p / len(cells)
        for c in cells:
            mass[c] = mass.get(c, 0.0) + share
    if total <= 0:
        raise ValueError("no country in the clue has any cells")
    cells = np.array(list(mass))
    vals = np.array(list(mass.values())) * (1.0 - background) / total
    order = np.argsort(-(vals + background * base.values(cells)), kind="stable")
    return HexMap(res=base.res, cells=cells[order], probs=vals[order], background=background, base=base)


class CountryTable:
    """Which cells belong to which countries, for turning a map into country probabilities.

    A border cell shared by k countries counts 1/k toward each.
    """

    def __init__(self, country_cells: dict[str, set[str]]):
        import pandas as pd
        from scipy import sparse

        self.codes = np.array(sorted(country_cells))
        owners: dict[str, list[int]] = {}
        for j, code in enumerate(self.codes):
            for c in country_cells[code]:
                owners.setdefault(c, []).append(j)
        self.cells = pd.Index(sorted(owners))
        rows, cols, vals = [], [], []
        for i, c in enumerate(self.cells):
            js = owners[c]
            rows += [i] * len(js)
            cols += js
            vals += [1.0 / len(js)] * len(js)
        self.matrix = sparse.csr_matrix((vals, (rows, cols)), shape=(len(self.cells), len(self.codes)))
        self.size = np.asarray(self.matrix.sum(axis=0)).ravel()  # each country's size in cells

    def probs(self, m: HexMap) -> np.ndarray:
        """Probability of each country (order of self.codes) under a map, background included.

        Country cells are all land, so the background each country gets is the
        land-tier value times its size. Probability on sea cells belongs to no
        country, so the values sum to a bit under 1.
        """
        out = m.background * m.base.tiers[0][0] * self.size
        idx = self.cells.get_indexer(m.cells.astype(str))
        ok = idx >= 0
        if ok.any():
            out = out + self.matrix[idx[ok]].T @ m.probs[ok]  # the explicit part; background counted above
        return out

    def top(self, m: HexMap) -> tuple[str, float]:
        p = self.probs(m)
        j = int(np.argmax(p))
        return str(self.codes[j]), float(p[j])
