"""How good are the vision-language model's answers on the practice photos? Nothing here opens a test set.

Settings (temperature, how much of the no-photo answer to take away, background, share and spread of the drawn
places) are fitted on road_a and checked on road_b, which shares no photographer with it. Scores are the
average log probability of the true hexagon (higher is better).

Usage: python scripts/judge_vlm.py --model Qwen3.5-9B --fit everyday_a --check everyday_b
"""

from __future__ import annotations

import argparse
import json

import h3
import numpy as np
from ask_vlm import OUT, PRACTICE, codes, practice, saved
from scipy.optimize import minimize

from astrolabe.borders import Borders
from astrolabe.geo import haversine_km
from astrolabe.hexmap import Base, from_points
from astrolabe.vlm import PLACE, PROMPTS, country_probs, parse_place


class Judge:
    def __init__(self):
        self.cells, self.codes = Borders().cells(3), codes()
        self.base = Base(3, frozenset().union(*self.cells.values()))
        self.size = np.array([len(self.cells[c]) for c in self.codes])

    def load(self, name: str, stem: str):
        """Photos with an answer, the answers, and what the model says without a photo (country questions only)."""
        f = OUT / name / f"{stem}.jsonl"
        got = saved(f)
        d = practice(name)
        d = d[d["id"].isin(got.keys())].reset_index(drop=True)
        blank = f.with_suffix(".blank.json")
        return d, [got[i] for i in d["id"]], json.loads(blank.read_text()) if blank.exists() else None

    def at_truth(self, d):
        """For each photo: which countries own its hexagon, and that hexagon's value on the blind map."""
        true = [h3.latlng_to_cell(a, b, 3) for a, b in zip(d["latitude"], d["longitude"])]
        return np.array([[c in self.cells[k] for k in self.codes] for c in true]), self.base.values(true)

    def countries(self, d, logp, blank, x, own, blind, per_cell: bool = False):
        t, minus, b = np.exp(x[0]), x[1], 1 / (1 + np.exp(-x[2]))
        p = country_probs(logp, blank, t, minus)
        if per_cell:  # as a likelihood: every hexagon of a country gets the country's value
            v = p / (p @ self.size)[:, None]
            here = np.where(own.any(1), (v * own).sum(1) / np.maximum(own.sum(1), 1), 0)
        else:
            here = (p / self.size * own).sum(1)
        return p, (1 - b) * here, b * blind

    def places(self, d, drawn, km: float):
        """The drawn places' map (no background) at the true hexagon, and the share of answers that had a position."""
        near, share = np.zeros(len(d)), np.zeros(len(d))
        for i, (a, lat, lon) in enumerate(zip(drawn, d["latitude"], d["longitude"])):
            spots = [p[1:] for p in map(parse_place, a) if p]
            share[i] = len(spots) / len(a)
            if spots:
                m = from_points(*zip(*spots), np.ones(len(spots)), bandwidth_km=km, background=0.0, base=self.base)
                near[i] = m.prob_at(lat, lon)
        return near, share


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen3.5-4B")
    ap.add_argument("--side", type=int, default=768)
    ap.add_argument("--fit", default="road_a", choices=PRACTICE)
    ap.add_argument("--check", default="road_b", choices=PRACTICE)
    a = ap.parse_args()
    j = Judge()
    sets = [s for s in dict.fromkeys([a.fit, a.check])]
    best = {}
    for ask in [p + v for v in ("", "_full") for p in PROMPTS]:
        stem = f"{a.model}_{ask}_{a.side}"
        if not (OUT / a.fit / f"{stem}.jsonl").exists():
            continue
        data = {}
        for s in sets:
            d, ans, blank = j.load(s, stem)
            if len(d):
                data[s] = (d, np.array(ans), np.array(blank), *j.at_truth(d))
        for per_cell in (False, True):
            for minus in ("none", "fitted"):
                def loss(x, s=a.fit, per_cell=per_cell, minus=minus, data=data):
                    d, lp, bl, own, blind = data[s]
                    x = [x[0], x[1] if minus == "fitted" else 0.0, x[2]]
                    _, here, bg = j.countries(d, lp, bl, x, own, blind, per_cell)
                    return -np.log(here + bg).mean()
                r = minimize(loss, [0.5, 0.3, -2.0], method="Nelder-Mead", options={"maxiter": 400})
                x = [r.x[0], r.x[1] if minus == "fitted" else 0.0, r.x[2]]
                line = f"{stem:32s} {'per hexagon' if per_cell else 'per country'} blank {minus:6s}"
                for s in data:
                    d, lp, bl, own, blind = data[s]
                    p, *_ = j.countries(d, lp, bl, x, own, blind, per_cell)
                    top = np.array(j.codes)[p.argmax(1)]
                    line += f" | {s} n={len(d)} score {-loss(r.x, s):.3f} first guess right {np.mean(top == d['country']):.1%}"
                print(line + f" | T {np.exp(x[0]):.2f} minus {x[1]:.2f} background {1 / (1 + np.exp(-x[2])):.3f}")
                if not best or r.fun < best["loss"]:
                    best = {"loss": r.fun, "stem": stem, "x": x, "per_cell": per_cell, "data": data}
    for ask in [p + v for v in ("", "_full") for p in PLACE]:
        stem = f"{a.model}_{ask}_{a.side}"
        if not best or not (OUT / a.fit / f"{stem}.jsonl").exists():
            continue
        for km in (50, 100, 200, 400):
            parts = {}
            for s in sets:
                d, drawn, _ = j.load(s, stem)
                if s not in best["data"] or not len(d):
                    continue
                d0, lp, bl, own, blind = best["data"][s]
                at = {i: k for k, i in enumerate(d0["id"])}
                keep = [i in at for i in d["id"]]
                d, drawn = d[keep].reset_index(drop=True), [x for x, k in zip(drawn, keep) if k]
                rows = [at[i] for i in d["id"]]
                _, here, bg = j.countries(d0, lp, bl, best["x"], own, blind, best["per_cell"])
                near, share = j.places(d, drawn, km)
                miss = [np.median([haversine_km(p[1], p[2], la, lo) for p in map(parse_place, x) if p] or [np.nan])
                        for x, la, lo in zip(drawn, d["latitude"], d["longitude"])]
                parts[s] = (here[rows], bg[rows], near, share, np.nanmedian(miss))

            def score(m, s, parts=parts):
                here, bg, near, share, _ = parts[s]
                b = 1 / (1 + np.exp(-best["x"][2]))
                return np.log(here * (1 - m * share) + (1 - b) * m * near * share + bg).mean()
            grid = np.linspace(0, 1, 21)
            m = max(grid, key=lambda m: score(m, a.fit))
            line = f"{stem:32s} added to {best['stem']} spread {km} km, share {m:.2f}"
            for s, v in parts.items():
                line += f" | {s} n={len(v[0])} score {score(m, s):.3f} (countries only {score(0, s):.3f}), typical miss {v[4]:.0f} km"
            print(line)


if __name__ == "__main__":
    main()
