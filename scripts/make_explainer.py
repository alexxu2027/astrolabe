"""Data for the animated explainer: one road photo, and the real maps at each step.

Reads the evidence maps of scripts/evidence.py and rebuilds the published map from the saved candidates: first the own
maps of the three image models that count most, then all image models combined, then the driving side added. (Adding the
image models one at a time would mislead: one alone, at its small weight, leaves a nearly flat map.) See cover_test for
when a part of the photo gets a bracket.

Writes site/explainer/data.js and photo.jpg. Not published: GitHub Pages stays off until Alex says so.

Usage: uv run python scripts/make_explainer.py [--id 1457788294571509]
"""

import argparse
import json

import h3
import numpy as np
import pandas as pd

from astrolabe.borders import Borders, outlines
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


def cover_test(z, size) -> dict | None:
    """What hiding one square at a time did to the certainty in the answer.

    The image models only see the middle square of a photo, and there any square hurts. So a place is marked only if it
    matters more, or less, than a typical one: the grey and the blurred test must agree on the pattern that is left
    (better than 95% of the same pattern shifted about), and the place must differ by more than the jitter in both.
    """
    b, sure, j = z["boxes"], z["sure"], int(z["jitter"])
    n = len(b)
    if n < 10 or j < 8:
        return None
    w, h = size
    s = min(w, h)
    left, top = (w - s) / 2, (h - s) / 2
    seen = (b[:, 0] + b[:, 2] > left) & (b[:, 0] < left + s) & (b[:, 1] + b[:, 3] > top) & (b[:, 1] < top + s)
    grey, soft = (sure[1 + j + k * n:1 + j + (k + 1) * n] - sure[0] for k in (0, 1))
    noise = float(np.abs(sure[1:1 + j] - sure[0]).max())
    eg, es = grey - np.median(grey[seen]), soft - np.median(soft[seen])
    rows, cols = len(np.unique(b[seen, 1])), len(np.unique(b[seen, 0]))
    g, e = eg[seen].reshape(rows, cols), es[seen].reshape(rows, cols)
    agree = lambda q: float(np.corrcoef(q.ravel(), e.ravel())[0, 1])
    shifted = [agree(np.roll(g, (y, x), (0, 1))) for y in range(rows) for x in range(cols) if x or y]
    chance = float(np.mean(np.array(shifted) >= agree(g)))
    marks = []
    if chance < 0.05:
        both = np.where(np.sign(eg) == np.sign(es), np.sign(eg) * np.minimum(abs(eg), abs(es)), 0) * seen
        for i in np.argsort(-abs(both)):
            if abs(both[i]) <= noise or len(marks) == 5:
                break
            x, y, bw, bh = (int(v) for v in b[i])
            if all(abs(x - o["box"][0]) >= bw * 0.8 or abs(y - o["box"][1]) >= bh * 0.8 for o in marks):
                marks.append({"box": [x, y, bw, bh], "change": round(float(both[i]), 3)})
    drops = -np.concatenate([grey[seen], soft[seen]])
    edge = float(np.abs(np.concatenate([grey[~seen], soft[~seen]])).max()) if (~seen).any() else None
    return {"tested": n, "low": round(float(np.quantile(drops, 0.05)), 3), "high": round(float(np.quantile(drops, 0.95)), 3),
            "edge": edge and round(edge, 4), "square": [left, top, s, s], "agree": round(agree(g), 2), "chance": round(chance, 2),
            "marks": marks}


def pieces(photo: str) -> list | None:
    """What StreetCLIP makes of each thing in the photo alone (scripts/pieces.py): its likeliest part of the world."""
    f = BLURRED / "evidence" / f"{photo}_pieces.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None


def reveal(photo: str) -> dict | None:
    """The driving-side model's answer while the photo is uncovered (scripts/reveal.py), with the grey cover."""
    f = BLURRED / "evidence" / f"{photo}_reveal.npz"
    if not f.exists():
        return None
    with np.load(f) as z:
        rank, left, shares = z["rank"], z["left"][0], z["shares"]
    return {"shares": shares.round(4).tolist(), "left": left[0].round(3).tolist(), "back": left[1].round(3).tolist(),
            "cols": rank.shape[1], "rank": "".join(f"{v:02x}" for v in (rank.clip(0, 1) * 255).round().astype(int).ravel())}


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
        """best: where the globe turns, the tallest hexagon of the likeliest country (the tallest of all can lie elsewhere,
        when a country wins by many smaller ones). tallest: the countries the tallest of all lies in, if not that one."""
        q = table.probs(m)
        first = str(table.codes[q.argmax()])
        spot = next((h3.cell_to_latlng(str(c)) for c in m.cells if str(c) in cells[first]), m.top)
        inside = sorted((i for i, c in enumerate(table.codes) if str(m.cells[0]) in cells[str(c)]), key=lambda i: -q[i])
        if first not in table.codes[inside]:
            more["tallest"] = [country_name(str(table.codes[i])) for i in inside]
        return {"kind": kind, "cells": show(m), "top": top(q), "best": [round(float(v), 2) for v in spot], **more}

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
    cover = cover_test(z, im.size)
    if cover:  # every test of the grey square: the certainty in the answer, and which country then leads
        j, n = int(z["jitter"]), cover["tested"]
        now = z["countries"][1 + j:1 + j + n].argmax(1)
        names = sorted({country_name(str(z["codes"][k])) for k in now})
        first = [names.index(country_name(str(z["codes"][k]))) for k in now]
        cover |= {"across": len(np.unique(z["boxes"][:, 0])), "whole": round(float(z["sure"][0]), 3), "names": names, "first": first,
                  "sure": z["sure"][1 + j:1 + j + n].round(3).tolist()}
        # how each country's chance moved in every test, and which country each hexagon belongs to, so the globe can follow
        runs = z["countries"][[0, *range(1 + j, 1 + j + n)]]
        most = np.argsort(-runs.max(0))[:16]
        codes = [str(z["codes"][k]) for k in most]
        own = [[k for k, c in enumerate(codes) if h in cells[c]] for h in index]
        cover["live"] = {"names": [country_name(c) for c in codes], "p": runs[:, most].round(3).tolist(),
                         "own": [max(o, key=lambda k: runs[0, most[k]]) if o else -1 for o in own]}
    data = {
        "size": list(im.size), "credit": info["credit"], "country": country_name(info["true"]), "lat": float(row["latitude"]),
        "lon": float(row["longitude"]), "answer": country_name(info["answer"]), "sure": round(sure, 3),
        "again": {"runs": len(again), "low": round(float(np.quantile(again, 0.05)), 3), "mid": round(float(np.median(again)), 3),
                  "high": round(float(np.quantile(again, 0.95)), 3), "same": int(sum(c == info["answer"] for c in info["first_256"]))},
        "p_left": round(float(side["p_left"]), 3), "road": round(road, 3),
        "patches": {"rows": rgb.shape[0], "cols": rgb.shape[1], "hex": "".join(f"{v:02x}" for v in rgb.ravel())},
        "cam": (z["cam"] / max(float(z["cam"].max()), 1e-9)).round(2).tolist(),
        "cover": cover, "pieces": pieces(a.id), "reveal": reveal(a.id),
        "steps": steps, "rings": [np.round(np.array(h3.cell_to_boundary(c))[:, ::-1], 2).ravel().tolist() for c in index],
        "land": outlines(),
    }
    f = OUT / "data.js"
    f.write_text("window.EXPLAINER = " + json.dumps(data, separators=(",", ":")) + ";\n", encoding="utf-8", newline="\n")
    print(f"wrote {f.relative_to(ROOT)} ({f.stat().st_size / 1e6:.2f} MB), {len(index)} hexagons, {len(data['land'])} outlines")
    for s in steps:
        print(f"{s.get('name', s['kind']):16s} {s['top'][:3]}")
    print(f"answer {data['answer']} {sure:.1%}, repeated {data['again']}")


if __name__ == "__main__":
    main()
