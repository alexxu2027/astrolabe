"""Data for the animated explainer: one road photo, and the real maps at each step.

Reads the evidence maps of scripts/evidence.py and rebuilds the published map from the saved candidates: first the own
maps of the three image models that count most, then all image models combined, then the driving side added. (Adding the
image models one at a time would mislead: one alone, at its small weight, leaves a nearly flat map.) A bracket is only
made where hiding that part with a grey and with a blurred square both moved the answer the same way, by more than the
jitter does.

Writes site/explainer/data.js and photo.jpg. Not published: GitHub Pages stays off until Alex says so.

Usage: uv run python scripts/make_explainer.py [--id 1457788294571509]
"""

import argparse
import json

import h3
import numpy as np
import pandas as pd
import shapely

from astrolabe.borders import COUNTRIES, Borders
from astrolabe.calibrate import corrected
from astrolabe.countries import country_name
from astrolabe.datasets import BLURRED, CANDIDATES, ROOT, Photos, get
from astrolabe.fusion import CountryTable, FusionModel, fuse, stack
from astrolabe.sources import MAP_SOURCES, load_side_clues, source_maps, streetclip_clue

OUT = ROOT / "site" / "explainer"
ALONE = ["plonk", "osv5m_baseline", "streetclip"]
NAMES = {"plonk": "PLONK (road)", "osv5m_baseline": "OSV-5M baseline", "streetclip": "StreetCLIP", "geoclip": "GeoCLIP",
         "plonk_yfcc": "PLONK (Flickr)", "drive_side": "Driving side"}
MOST = 260  # hexagons kept per step


def land() -> list:
    """Coarse country outlines for the globe: [lon, lat, lon, lat, ...] per piece, small islands left out."""
    out = []
    for f in json.loads(COUNTRIES.read_text(encoding="utf-8"))["features"]:
        g = shapely.geometry.shape(f["geometry"])
        if g.area < 0.15:
            continue
        g = g.simplify(0.25)
        for p in getattr(g, "geoms", [g]):
            if len(p.exterior.coords) > 3:
                out.append(np.round(np.array(p.exterior.coords)[:, :2], 1).ravel().tolist())
    return out


def brackets(z, most: int = 5) -> list[dict]:
    """The places whose hiding moved the certainty in the answer, both ways of hiding agreeing, beyond chance."""
    b, sure, j = z["boxes"], z["sure"], int(z["jitter"])
    n = len(b)
    if n < 10 or j < 8:
        return []
    noise = float(np.abs(sure[1:1 + j] - sure[0]).max())
    grey, soft = (sure[1 + j + k * n:1 + j + (k + 1) * n] - sure[0] for k in (0, 1))
    both = np.where(np.sign(grey) == np.sign(soft), np.sign(grey) * np.minimum(abs(grey), abs(soft)), 0)
    out = []
    for i in np.argsort(-abs(both)):
        if abs(both[i]) <= noise or len(out) == most:
            break
        x, y, w, h = (int(v) for v in b[i])
        if all(abs(x - o["box"][0]) >= w * 0.8 or abs(y - o["box"][1]) >= h * 0.8 for o in out):
            out.append({"box": [x, y, w, h], "change": round(float(both[i]), 3)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", default="1457788294571509")
    a = ap.parse_args()
    ds = get("osv5m")
    row = pd.read_csv(ds.sample, dtype={"id": str}, keep_default_na=False).set_index("id").loc[a.id]
    folder = BLURRED / "evidence"
    info = json.loads((folder / f"{a.id}.json").read_text(encoding="utf-8"))
    with np.load(folder / f"{a.id}.npz") as f:
        z = {k: f[k] for k in f}

    model = FusionModel.load(ROOT / "results" / "fusion_model.json")
    cells = Borders().cells(model.raw["res"])
    from astrolabe.hexmap import Base
    base = Base(model.raw["res"], frozenset().union(*cells.values()), sea_share=model.raw["sea_share"])
    table, codes = CountryTable(cells), list(cells)
    curve = json.loads((ROOT / "results" / "confidence.json").read_text(encoding="utf-8"))["model"]

    from astrolabe.countries import CountryLookup
    from astrolabe.datasets import CACHE
    from astrolabe.priors.streetclip_prior import StreetCLIPPrior
    sample = pd.read_csv(ds.sample, dtype={"id": str}, keep_default_na=False)
    sc = StreetCLIPPrior(CountryLookup(ROOT / "data" / "osv5m" / "test.csv", exclude_ids=sample["id"]))
    sc.encoder.load_cache(CACHE / f"streetclip_{ds.sample.stem}.npz")
    clue = streetclip_clue(sc.country_probs(sc.encoder.cache[a.id][1][None])[0], sc.codes)
    cands = {}
    for k in MAP_SOURCES:
        with np.load(CANDIDATES / f"{k}.npz") as d:
            j = int(np.flatnonzero(d["ids"] == a.id)[0])
            cands[k] = (d["lats"][j], d["lons"][j], d["weights"][j])
    side = load_side_clues("osv5m", [a.id], codes)[0]
    st = stack(source_maps(cands, clue, {"drive_side": side}, model.settings, base, cells))
    road = float(z["road_like"][0])
    w = model.weights_for(road)

    index: dict[str, int] = {}

    def show(m) -> list:
        """[hexagon number, probability, ...] for the likeliest hexagons, up to 95% of the map."""
        t = m.totals
        n = min(MOST, len(t), int(np.searchsorted(np.cumsum(t), 0.95)) + 1)
        return [v for c, p in zip(m.cells[:n], t[:n]) for v in (index.setdefault(str(c), len(index)), float(f"{p:.3g}"))]

    def top(q, k: int = 5) -> list:
        return [[country_name(str(table.codes[i])), round(float(q[i]), 4)] for i in np.argsort(-q)[:k]]

    def step(kind: str, m, **more) -> dict:
        return {"kind": kind, "cells": show(m), "top": top(table.probs(m)), "best": [round(float(v), 2) for v in m.top], **more}

    steps = []
    for s in ALONE:
        k = model.sources.index(s)
        steps.append(step("alone", fuse(st, np.eye(len(w))[k]), name=NAMES[s], weight=round(float(w[k]), 2)))
    no_side = np.where(np.array(model.sources) == "drive_side", 0, w)
    steps += [step("images", fuse(st, no_side)), step("all", fuse(st, w))]
    end = table.probs(fuse(st, w))
    i = int(end.argmax())
    sure = float(corrected(np.array([end[i]]), np.array([road]), curve)[0])
    if str(table.codes[i]) != info["answer"] or abs(sure - info["sure_published"]) > 0.005:
        raise SystemExit(f"rebuilt: {table.codes[i]} {sure:.3f}; evidence file: {info['answer']} {info['sure_published']:.3f}")

    OUT.mkdir(parents=True, exist_ok=True)
    im = Photos(ds).open(a.id, row["path"]).convert("RGB")
    im.save(OUT / "photo.jpg", quality=88)
    rgb = (z["patches"] * 255).round().astype(int)
    again = np.array(info["sure_256"])
    marks = brackets(z)
    data = {
        "size": list(im.size), "credit": info["credit"], "country": country_name(info["true"]), "lat": float(row["latitude"]),
        "lon": float(row["longitude"]), "answer": country_name(info["answer"]), "sure": round(sure, 3),
        "again": {"runs": len(again), "low": round(float(np.quantile(again, 0.05)), 3), "mid": round(float(np.median(again)), 3),
                  "high": round(float(np.quantile(again, 0.95)), 3), "same": int(sum(c == info["answer"] for c in info["first_256"]))},
        "p_left": round(float(side["p_left"]), 3), "road": round(road, 3),
        "patches": {"rows": rgb.shape[0], "cols": rgb.shape[1], "hex": "".join(f"{v:02x}" for v in rgb.ravel())},
        "cam": (z["cam"] / max(float(z["cam"].max()), 1e-9)).round(2).tolist(),
        "brackets": marks, "tested": len(z["boxes"]), "jitter": int(z["jitter"]),
        "steps": steps, "rings": [np.round(np.array(h3.cell_to_boundary(c))[:, ::-1], 2).ravel().tolist() for c in index],
        "land": land(),
    }
    f = OUT / "data.js"
    f.write_text("window.EXPLAINER = " + json.dumps(data, separators=(",", ":")) + ";\n", encoding="utf-8", newline="\n")
    print(f"wrote {f.relative_to(ROOT)} ({f.stat().st_size / 1e6:.2f} MB), {len(index)} hexagons, {len(data['land'])} outlines")
    print(f"brackets: {marks}")
    for s in steps:
        print(f"{s.get('name', s['kind']):16s} {s['top'][:3]}")
    print(f"answer {data['answer']} {sure:.1%}, repeated {data['again']}")


if __name__ == "__main__":
    main()
