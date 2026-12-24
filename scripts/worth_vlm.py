"""The cheap check of docs/plan_everyday.md for the vision-language model: does it add to today's map on the tune halves?

At most three versions may ever be scored. Each one's settings are written to results/vlm_settings_C<k>.json
beforehand, from practice photos only (scripts/judge_vlm.py). A version is scored once: its result is never overwritten.
Besides the overall gain it saves the average gain by how often people photograph a place, to look for signs that the
model has seen these photos before. Sums and ranges only, nothing per photo.

Usage: python scripts/worth_vlm.py --try 1 [--dry]
"""

import argparse
import json

import h3
import numpy as np
from ask_vlm import answers, codes, saved

from astrolabe.datasets import ROOT
from astrolabe.trainset import BIG
from astrolabe.vlm import answer_map, country_probs
from astrolabe.worth import compare, load, worth

SETS = ("im2gps3k", "osv5m")


def maps_for(s: dict, ds: str) -> dict:
    """One map per tune photo. A photo without an answer is an error, not a photo without a clue."""
    d, names = load(ds), codes()
    f = answers(ds, s["model"], s["ask"], s["side"])
    said, blank = saved(f), json.loads(f.with_suffix(".blank.json").read_text(encoding="utf-8"))
    drawn = saved(answers(ds, s["model"], s["place"], s["side"])) if s["place_share"] else {}
    out = {}
    for i in d["ids"]:
        p = country_probs(said[i], blank, s["temperature"], s["minus_blank"])
        out[i] = answer_map(dict(zip(names, p)), drawn[i] if s["place_share"] else [], d["cells"], d["base"],
                            s["background"], s["place_share"], s["bandwidth_km"])
    return out


def photographed(lats, lons) -> np.ndarray:
    """How many open-licence Flickr photos (2004 to 2014) were taken in each photo's hexagon."""
    import duckdb

    d = duckdb.sql(f"SELECT lat, lon FROM '{(BIG / 'yfcc' / 'meta' / 'eligible.parquet').as_posix()}'").df()
    spots, n = np.unique(np.round(d[["lat", "lon"]].to_numpy(float), 1), axis=0, return_counts=True)  # 11 km steps: fast
    count: dict[str, int] = {}
    for (a, b), k in zip(spots, n):
        c = h3.latlng_to_cell(a, b, 3)
        count[c] = count.get(c, 0) + int(k)
    return np.array([count.get(h3.latlng_to_cell(a, b, 3), 0) for a, b in zip(lats, lons)])


def groups(ds: str, maps: dict) -> dict:
    d = load(ds)
    before, after, _ = compare(d["maps"], [maps[i] for i in d["ids"]], d["lat"], d["lon"], d["photographer"])
    g, n, out = after - before, photographed(d["lat"], d["lon"]), {}
    for name, x, words in (("how often the place is photographed", n, ("rarely", "sometimes", "often")),
                           ("how well today's map does", before, ("badly", "fairly", "well"))):
        a, b = np.quantile(x, [1 / 3, 2 / 3])
        for w, m in zip(words, (x <= a, (x > a) & (x <= b), x > b)):
            out[f"{name}: {w}"] = {"photos": int(m.sum()), "photographers": len(np.unique(d["photographer"][m])),
                                   "gain": float(g[m].mean()) if m.any() else None}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--try", dest="k", type=int, required=True, choices=[1, 2, 3])
    ap.add_argument("--dry", action="store_true", help="only check that every answer and map is there; scores nothing")
    a = ap.parse_args()
    s = json.loads((ROOT / "results" / f"vlm_settings_C{a.k}.json").read_text(encoding="utf-8"))
    file = ROOT / "results" / f"everyday_worth_C{a.k}.json"
    if file.exists():
        raise SystemExit(f"{file.name} exists: that try has been used")
    if a.k > 1 and not file.with_name(f"everyday_worth_C{a.k - 1}.json").exists():
        raise SystemExit("tries go in order")
    new = {ds: maps_for(s, ds) for ds in SETS}
    for ds, maps in new.items():
        print(f"{ds}: {len(maps)} maps, largest gap from summing to 1: "
              f"{max(abs(m.probs.sum() + m.background - 1) for m in maps.values()):.1e}")
    if a.dry:
        return
    out = {"settings": s, **worth(new, tries=a.k)}
    file.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")  # saved first: the try is now used
    out["groups"] = {ds: groups(ds, maps) for ds, maps in new.items()}
    file.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
