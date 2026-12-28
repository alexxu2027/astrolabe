"""Steps B and D of docs/plan_spots.md: is a suggested spot right (within 300 m) often enough to be shown? Local only.

--step rule   sets the chance of being right from each spot's share, on the old practice photos and one part of the new
              ones, and confirms it on the other part (other people). Writes results/spots_rule.json
--step test   the test half, once. Refuses unless the rule passed. Writes results/spots_test.json

Only sums are saved. A list for looking at mistakes goes to data/blurred/vlm/<set>/spots.csv, never committed.

Usage: python scripts/judge_spots.py --step rule
"""

import argparse
import json
import zlib

import numpy as np
import pandas as pd
from judge_names import maps_now, readings
from read_twice import practice

from astrolabe.datasets import BLURRED, ROOT
from astrolabe.geo import haversine_km
from astrolabe.names import look_up_all, places_of
from astrolabe.spots import MOST, find_spots

RIGHT_KM, AREA_KM = 0.3, 25
SHOWN, LOW, FEWEST = 0.8, 0.6, 30  # the marks of the plan
RULE, TEST = ROOT / "results" / "spots_rule.json", ROOT / "results" / "spots_test.json"


def best(name: str) -> pd.DataFrame:
    """One row per photo with a listed name: its best spot, how far off that is, and how near the right one was listed."""
    d, got = practice(name).set_index("id"), readings(name)
    found = look_up_all(sorted({n for v in got.values() for _, n in v}))
    places = {i: {n: p for _, n in v if (p := places_of(n, found, MOST)) is not None and len(p)} for i, v in got.items()}
    places = {i: p for i, p in places.items() if p}
    rows = []
    for (i, p), area in zip(places.items(), maps_now(list(places)), strict=True):
        lat, lon = d.at[i, "lat"], d.at[i, "lon"]
        spots = find_spots(p, area)
        if not spots:
            continue
        km = min(haversine_km(lat, lon, x["lat"].to_numpy(), x["lon"].to_numpy()).min() for x in p.values())
        close = {n: x[haversine_km(lat, lon, x["lat"].to_numpy(), x["lon"].to_numpy()) <= AREA_KM] for n, x in p.items()}
        given = find_spots(close, area)
        rows.append({"id": i, "person": d.at[i, "person"], "share": spots[0].share, "names": len(spots[0].names),
                     "what": " | ".join(spots[0].names), "km": float(haversine_km(lat, lon, spots[0].lat, spots[0].lon)),
                     "listed_km": float(km), "left": sum(s.share > spots[0].share / 10 for s in spots),
                     "share_given": given[0].share if given else 0.0,
                     "km_given": float(haversine_km(lat, lon, given[0].lat, given[0].lon)) if given else np.inf})
    r = pd.DataFrame(rows)
    r.to_csv(BLURRED / "vlm" / name / "spots.csv", index=False)
    return r


def logit(share) -> np.ndarray:
    p = np.clip(np.asarray(share, float), 1e-9, 1 - 1e-9)
    return np.clip(np.log(p / (1 - p)), -7, 7)


def fit(share, right) -> tuple[float, float]:
    """Chance of being right = 1 / (1 + exp(-(a + b * logit(share))))."""
    from scipy.optimize import minimize
    x, y = logit(share), np.asarray(right, float)
    a, b = minimize(lambda w: np.logaddexp(0, -(2 * y - 1) * (w[0] + w[1] * x)).sum() + 0.01 * w[1] ** 2, [0.0, 0.3]).x
    return float(a), float(b)


def chance(share, rule) -> np.ndarray:
    return 1 / (1 + np.exp(-(rule[0] + rule[1] * logit(share))))


def shown(r: pd.DataFrame, rule, photos: int, share: str = "share", km: str = "km") -> dict:
    """How many photos get a spot and how many of these are right, with people redrawn for the range."""
    s = r[chance(r[share], rule) >= SHOWN]
    ok, rng = (s[km] <= RIGHT_KM).to_numpy(float), np.random.default_rng(0)
    out = {"photos": photos, "with a listed name": len(r), "shown": len(s), "right": int(ok.sum()),
           "share right": float(ok.mean()) if len(s) else None}
    if len(s):
        who = pd.factorize(s["person"])[0]
        total, n = np.bincount(who, ok), np.bincount(who)
        draw = rng.integers(len(n), size=(5000, len(n)))
        k = ok.sum()  # redrawing can't widen 100% right, so the range of a plain count is taken too, whichever is wider
        from scipy.stats import beta
        a, b = np.quantile(total[draw].sum(1) / n[draw].sum(1), [0.025, 0.975])
        out |= {"low": float(min(a, beta.ppf(0.025, k, len(s) - k + 1) if k else 0)),
                "high": float(max(b, beta.ppf(0.975, k + 1, len(s) - k) if k < len(s) else 1)),
                "right within 1 km": int((s[km] <= 1).sum()), "right within 25 km": int((s[km] <= 25).sum()),
                "two or more names agree": int((s["names"] > 1).sum()),
                "of these, right": int(ok[(s["names"] > 1).to_numpy()].sum())}
    out["right spot listed"] = int((r["listed_km"] <= RIGHT_KM).sum())
    out["best spot right, shown or not"] = int((r[km] <= RIGHT_KM).sum())
    out["several spots left"] = int((r["left"] > 1).sum())
    return out


def rule_step() -> None:
    new, old = best("spots"), pd.concat([best("names"), best("names2")])
    part = np.array([zlib.crc32(f"rule:{p}".encode()) % 2 for p in new["person"]])
    people = practice("spots")["person"].map(lambda p: zlib.crc32(f"rule:{p}".encode()) % 2)
    first = pd.concat([old, new[part == 0]])
    rule = fit(first["share"], first["km"] <= RIGHT_KM)
    sure = shown(new[part == 1], rule, int((people == 1).sum()))
    out = {"rule": rule, "set on": shown(first, rule, 4000 + int((people == 0).sum())), "confirmed on": sure,
           "passes": bool(sure["shown"] and sure["share right"] >= SHOWN)}
    print(json.dumps(out, indent=2))
    RULE.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")


def test_step() -> None:
    if TEST.exists():
        raise SystemExit("the test half has been used")
    rule = json.loads(RULE.read_text(encoding="utf-8"))
    if not rule["passes"]:
        raise SystemExit("the rule didn't pass on the practice half")
    r = best("spots_test")
    n = len(practice("spots_test"))
    out = shown(r, rule["rule"], n)
    out["passes"] = bool(out["shown"] >= FEWEST and out["share right"] >= SHOWN and out["low"] > LOW)
    out["with the true area given"] = shown(r[r["share_given"] > 0], rule["rule"], n, "share_given", "km_given")
    TEST.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True, choices=["rule", "test"])
    {"rule": rule_step, "test": test_step}[ap.parse_args().step]()
