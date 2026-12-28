"""From the right area to the exact spot: which listed place do the names in a photo point to, and can it be trusted?

Step 2 of the names idea (docs/plan_spots.md). The map isn't changed. Every listed place with one of the names is a
possible spot. It scores higher if the map finds its area likely, if its name is rare, and above all if other names from
the photo stand close to it. The scores of all spots, and of "none of them", are then turned into shares.
"""

from __future__ import annotations

from dataclasses import dataclass

import h3
import numpy as np
import pandas as pd

from .hexmap import HexMap
from .names import counts, words

NEAR_KM = 0.3
MOST = 100_000  # a name at more places than this says nothing; a big chain is under it and helps if another name agrees
LISTED = 110e6  # places and sights in the list


@dataclass(frozen=True)
class Rule:
    hit: float = 0.4  # how often a name that was read is in the list near the photo (step B of docs/plan_names.md)
    street: float = 30  # listed places within reach on a typical shop street
    extra: float = 1  # places added to each name's count, for places missing from the list


@dataclass
class Spot:
    lat: float
    lon: float
    names: list[str]  # the names that stand there
    share: float  # this spot's share among all spots and "none of them"; not yet a chance of being right


def different(names: list[str]) -> list[str]:
    """Without names that are part of a longer one ("CIGAR" of "THE DECENT CIGAR EMPORIUM"): those aren't a second sign."""
    out: list[str] = []
    for n in sorted(set(names), key=lambda x: (-len(words(x)), -len(x), x)):
        w = words(n)
        if not any(set(w) <= set(words(m)) or "".join(w) in "".join(words(m)) for m in out):
            out.append(n)
    return out


def _xyz(lat, lon) -> np.ndarray:
    a, b = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    return 6371.0 * np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], 1)


def find_spots(places: dict[str, pd.DataFrame], area: HexMap, rule: Rule = Rule(), top: int = 5) -> list[Spot]:
    """The likeliest spots, best first. `places`: each name's listed places (names.places_of with many=MOST).

    Towns are left out: their one point isn't a spot. One listed place that carries two of the names counts once.
    """
    from scipy.spatial import cKDTree

    names = different([n for n, d in places.items() if d is not None and len(d)])
    rows = []
    for k, n in enumerate(names):
        d = places[n]
        d = d[d["source"] != "town"][["lat", "lon", "name"]].drop_duplicates()
        rows.append(d.assign(who=k, count=len(d)))
    d = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if not len(d):
        return []
    xyz = _xyz(d["lat"], d["lon"])
    tree = cKDTree(xyz)
    who = d["who"].to_numpy()
    odds = rule.hit / (1 - rule.hit) * LISTED / rule.street / (d["count"].to_numpy() + rule.extra)
    # The map's share of the hexagon, spread evenly over its listed places; a spot covers a street's worth of them.
    cells = np.array([h3.latlng_to_cell(a, b, area.res) for a, b in zip(d["lat"], d["lon"])])
    one, where = np.unique(cells, return_inverse=True)
    likely = dict(zip(area.cells.tolist(), area.totals.tolist()))
    share = np.array([likely.get(c) or area.bg_of(c) for c in one])
    listed = np.maximum(counts().drop(columns="town", errors="ignore").sum(axis=1).reindex(one).fillna(0).to_numpy(float), rule.street)
    log = np.log(share / listed * rule.street)[where] + np.log(odds)
    near = tree.query_pairs(NEAR_KM, output_type="ndarray") if len(names) > 1 else np.empty((0, 2), int)
    near = near[who[near[:, 0]] != who[near[:, 1]]]
    with_whom: dict[int, dict[int, int]] = {}
    for a, b in near.tolist():
        for i, j in ((a, b), (b, a)):
            if (d["lat"].iat[i], d["lon"].iat[i], d["name"].iat[i]) != (d["lat"].iat[j], d["lon"].iat[j], d["name"].iat[j]):
                with_whom.setdefault(i, {}).setdefault(int(who[j]), j)
    for i, others in with_whom.items():
        log[i] += sum(np.log(odds[j]) for j in others.values())
    out, left, mass = [], np.ones(len(d), bool), 0.0
    for i in np.argsort(-log, kind="stable"):  # places close to a better one are the same spot
        if not left[i]:
            continue
        left[tree.query_ball_point(xyz[i], NEAR_KM)] = False
        value = float(np.exp(min(log[i], 600)))
        mass += value
        if len(out) < top:
            there = [i, *with_whom.get(i, {}).values()]
            out.append(Spot(float(d["lat"].iloc[there].mean()), float(d["lon"].iloc[there].mean()),
                            [names[who[j]] for j in there], value))
    for s in out:
        s.share /= mass + 1  # 1: none of these spots
    return out
