"""The cheap check of docs/plan_everyday.md: does a finished everyday model add to today's map on the tune halves?

At most three versions may ever be scored here, each chosen on val beforehand. A version is
scored once: its result file is never overwritten.

Usage: python scripts/gpu.py --card 3 -- python scripts/worth_everyday.py --name v1 --try 1
"""

import argparse
import json

import numpy as np
import torch
from train_everyday import DEV, Maps, scaled

from astrolabe.datasets import ROOT
from astrolabe.everyday import FEATURES, RUNS, load_road, to_hexmap
from astrolabe.worth import compare, load, worth


def maps_for(m: Maps, s: dict, ds: str) -> dict:
    d, parts = load(ds), []
    for e in m.cfg.encoders:
        with np.load(FEATURES / e / "tune" / f"{ds}.npz") as z:
            assert z["ids"].tolist() == list(d["ids"])
            parts += [torch.from_numpy(z["x"][:, k]) for k in m.cfg.layers]
    ans, out = m.answers(scaled(parts)), {}
    for i in range(0, len(d["ids"]), 128):
        p = m.full(ans, {**s, "background": 0.0}, slice(i, i + 128)).cpu().numpy()
        out |= {k: to_hexmap(row, s["background"], m.grid, d["base"]) for k, row in zip(d["ids"][i:i + 128], p)}
    return out


def road_groups(maps: dict) -> dict:
    """The road gain apart for photographers our model trained on: most road tune photos are by them, which can flatter it."""
    d, r = load("osv5m"), load_road()
    known = np.isin(np.asarray(d["photographer"], str), r["who"][r["split"] == "train"].astype(str).unique())
    before, after, _ = compare(d["maps"], [maps[i] for i in d["ids"]], d["lat"], d["lon"], d["photographer"])
    g = after - before
    return {k: {"photos": int(m.sum()), "gain": float(g[m].mean()) if m.any() else None}
            for k, m in (("photographer in our training photos", known), ("photographer new to our model", ~known))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--try", dest="k", type=int, required=True, choices=[1, 2, 3])
    args = ap.parse_args()
    file = ROOT / "results" / f"everyday_worth_B{args.k}.json"
    if file.exists():
        raise SystemExit(f"{file.name} exists: that try has been used")
    if args.k > 1 and not file.with_name(f"everyday_worth_B{args.k - 1}.json").exists():
        raise SystemExit("tries go in order")
    m, s = Maps.load(RUNS / args.name / "model.pt")
    with torch.no_grad():
        new = {ds: maps_for(m, s, ds) for ds in ("im2gps3k", "osv5m")}
    m = None
    if DEV == "cuda":
        torch.cuda.empty_cache()
    out = {"version": args.name, "settings": s, **worth(new, tries=args.k)}
    file.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")  # saved first: the try is now used
    out["road_by_photographer"] = road_groups(new["osv5m"])
    file.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
