"""Step D of docs/plan_names.md: do names looked up on the map add to today's map? One try, on the tune halves.

The settings come from results/names_settings.json, chosen on practice photos. A result is never overwritten. Without a
bar, it also saves the gain on the photos with a name, how often the right spot is listed, and how often the first one is
within 1 km. Sums and ranges only, nothing per photo.

Usage: python scripts/worth_names.py [--dry | --practice]
"""

import argparse
import json

import numpy as np
from judge_names import clue, maps_now, readings, usable
from read_twice import practice

from astrolabe.datasets import ROOT
from astrolabe.geo import haversine_km
from astrolabe.names import clue_map
from astrolabe.worth import compare, load, worth

SETS = ("im2gps3k", "osv5m")


def clues(name: str, s: dict, base) -> tuple[dict, dict]:
    """Photo -> its map from the names (None without one), and photo -> the listed spots (lat, lon)."""
    got, at = usable(readings(name))
    maps = {i: clue_map([clue(n, at, s["few"], s["near"], s["states"]) for _, n in v], s["spread"], base)
            for i, v in got.items()}
    spots = {i: np.concatenate([at[n][["lat", "lon"]].to_numpy(float) for _, n in v]) for i, v in got.items() if v}
    return maps, {i: x for i, x in spots.items() if len(x)}


def listed(d: dict, maps: dict, spots: dict) -> dict:
    """How good the list of spots is. The first spot is the one whose hexagon today's map and the names together like
    best; spots in the same hexagon keep the order of the list."""
    near, first, first25 = [], [], []
    for i, now, lat, lon in zip(d["ids"], d["maps"], d["lat"], d["lon"]):
        if i not in spots or maps[i] is None:
            continue
        x = spots[i]
        km = haversine_km(lat, lon, x[:, 0], x[:, 1])
        like = [now.prob_at(a, b) * maps[i].prob_at(a, b) / now.base.values([cell(a, b, now.res)])[0] for a, b in x]
        k = int(np.argmax(like))
        near.append(km.min())
        first.append(km[k] <= 1)
        first25.append(km[k] <= 25)
    near = np.array(near)
    return {"photos with a listed spot": len(near), "right spot listed (1 km)": int((near <= 1).sum()),
            "a listed spot within 25 km": int((near <= 25).sum()), "first spot within 1 km": int(np.sum(first)),
            "first spot within 25 km": int(np.sum(first25))}


def cell(lat: float, lon: float, res: int) -> str:
    import h3
    return h3.latlng_to_cell(lat, lon, res)


def extras(d: dict, maps: dict, spots: dict) -> dict:
    before, after, _ = compare(d["maps"], [maps[i] for i in d["ids"]], d["lat"], d["lon"], d["photographer"])
    named, g = np.array([maps[i] is not None for i in d["ids"]]), after - before
    return {"photos with a name": int(named.sum()),
            "photographers with a name": len(np.unique(np.asarray(d["photographer"])[named])),
            "gain on photos with a name": float(g[named].mean()) if named.any() else None,
            "of these, gained": int((g[named] > 0).sum()), "gain on the others": float(g[~named].mean()),
            **listed(d, maps, spots)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true", help="only check that every tune photo has been read; scores nothing")
    ap.add_argument("--practice", action="store_true", help="try the code on the practice photos; saves nothing")
    a = ap.parse_args()
    s = json.loads((ROOT / "results" / "names_settings.json").read_text(encoding="utf-8"))
    if a.practice:
        p = practice("names2")
        d = {"ids": p["id"].tolist(), "lat": p["lat"].to_numpy(), "lon": p["lon"].to_numpy(),
             "photographer": p["person"].to_numpy(), "maps": maps_now(p["id"].tolist())}
        print(json.dumps(extras(d, *clues("names2", s, d["maps"][0].base)), indent=2))
        return
    file = ROOT / "results" / "names_worth.json"
    if file.exists():
        raise SystemExit(f"{file.name} exists: the one try has been used")
    new = {ds: clues(ds, s, load(ds)["base"]) for ds in SETS}
    if a.dry:
        print("every photo has been read and sorted")
        return
    out = {"settings": s, **worth({ds: m for ds, (m, _) in new.items()})}
    file.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")  # saved first: the try is now used
    out["without a bar"] = {ds: extras(load(ds), *new[ds]) for ds in SETS}
    file.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
