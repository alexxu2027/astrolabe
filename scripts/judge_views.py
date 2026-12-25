"""The whole photo, only for everyday photos: scores docs/plan_views_everyday.md once, on the test halves. Sums and ranges only.

Photos the road switch calls clearly everyday get a new map, with weights fitted on the tune halves; the rest keep today's.
  whole    three views of the photo, 256 PLONK draws each
  middle   the middle square with 768 draws: the fair comparison
  today    the saved scores of the published map

Usage: python scripts/judge_views.py [--dry]     (--dry rebuilds today's map for the changed test photos and stops)
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import fuse as F
import numpy as np
import pandas as pd

from astrolabe.borders import Borders
from astrolabe.countries import CountryLookup
from astrolabe.datasets import BLURRED, DATASETS, ROOT, get
from astrolabe.fusion import FusionModel, Pool, Stack, gated
from astrolabe.halves import tune_mask
from astrolabe.keep import MAX_LOSS, MIN_GAIN, gain
from astrolabe.priors.streetclip_prior import StreetCLIPPrior
from astrolabe.sources import MAP_SOURCES, TRAINED_SOURCES, add_trained_clues, load_text_clues, streetclip_clue
from astrolabe.views import EVERYDAY_BELOW, average
from astrolabe.worth import load

OUT = ROOT / "results" / "views_everyday.json"
VIEWS = {"whole": (0, 1, 2), "middle": (0, 3, 4)}  # columns of the PLONK files; the rest have only 0 to 2


def photos(name: str, borders: Borders, codes: list) -> pd.DataFrame:
    """Every photo of a set: truth, half, switch, saved score and, for each version, the inputs of its map."""
    ds = get(name)
    s = pd.read_csv(ds.sample, dtype={"id": str}, keep_default_na=False)
    s = s.assign(lat=s["latitude"].astype(float), lon=s["longitude"].astype(float), tune=tune_mask(s))
    saved = pd.read_csv(BLURRED / f"fused_scores_{name}.csv", dtype={"id": str}, keep_default_na=False)
    if (saved["country"] == "").any():
        raise ValueError(f"{name}: a photo without a country")
    d = s[["id", "lat", "lon", "tune"]].merge(saved, on="id", validate="one_to_one")
    assert len(d) == len(s) and ((d["half"] == "tune") == d["tune"]).all(), f"{name}: the halves don't match the saved scores"
    ids = d["id"].tolist()

    prior = StreetCLIPPrior(CountryLookup(ROOT / "data" / "osv5m" / "test.csv", exclude_ids=s["id"]))
    prior.encoder.load_cache(F.CACHE / f"streetclip_{ds.sample.stem}.npz")
    guess = prior.country_probs(np.stack([prior.encoder.cache[i][1] for i in ids]))
    clues = add_trained_clues(load_text_clues(name, ids, borders), name, ids, codes)
    now = {}
    for n in MAP_SOURCES:
        with np.load(F.CAND / f"{n}{ds.tag}.npz", allow_pickle=False) as z:
            at = {str(i): k for k, i in enumerate(z["ids"])}
            idx = [at[i] for i in ids]
            now[n] = [z[k][idx] for k in ("lats", "lons", "weights")]
    d["today"] = [({n: tuple(v[i] for v in now[n]) for n in MAP_SOURCES}, (streetclip_clue(guess[i], prior.codes), clues[i]))
                  for i in range(len(ids))]

    d["changes"] = d["road_like"] < EVERYDAY_BELOW
    new: dict[str, dict] = {v: {} for v in VIEWS}
    clue_of = dict(zip(ids, clues, strict=True))
    for half, folder in (("tune", "views"), ("test", "views_test")):
        want = set(d["id"][(d["half"] == half) & d["changes"]])
        got = {}
        for n in ("streetclip", *MAP_SOURCES):
            with np.load(BLURRED / folder / f"{n}_{name}.npz", allow_pickle=False) as z:
                got[n] = {k: z[k] for k in z.files}
        order = got["streetclip"]["ids"].tolist()
        if any(x["ids"].tolist() != order for x in got.values()) or not want <= set(order):
            raise ValueError(f"{name} {half}: photos missing or in another order")
        p = np.stack([prior.country_probs(got["streetclip"]["emb"][:, v]) for v in range(3)], 1)
        for i, photo in enumerate(order):
            if photo not in want:
                continue
            for v, cols in VIEWS.items():
                cands = {}
                for n in MAP_SOURCES:
                    use = cols if n.startswith("plonk") or v == "whole" else (0,)
                    cands[n] = average([tuple(got[n][k][i, c] for k in ("lats", "lons", "weights")) for c in use])
                new[v][photo] = (cands, (streetclip_clue(p[i].mean(0) if v == "whole" else p[i, 0], prior.codes), clue_of[photo]))
    for v in VIEWS:
        d[v] = [new[v].get(i) for i in ids]
    return d


def pool(rows: list, share=None) -> Pool:
    """rows: (stack, switch value) per photo."""
    return Pool([Stack(cells=None, tiers=None, logp=gated(s[0], g), counts=s[1], base=None) for s, g in rows],
                [s[2] for s, _ in rows], share)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: this has been scored")
    model, borders = FusionModel.load(ROOT / "results" / "fusion_model.json"), Borders()
    raw, cells, base = model.raw, borders.cells(model.raw["res"]), load("osv5m")["base"]
    usable = np.array([raw["settings"][n].get("tune_photos_fired", 10**9) >= 10 for n in model.sources])
    d = pd.concat([photos(n, borders, list(cells)).assign(ds=n) for n in DATASETS], ignore_index=True)
    test, tune = d[(d["half"] == "test") & d["changes"]], d[d["half"] == "tune"]

    def build(part: pd.DataFrame, col: str) -> list:
        jobs = [(*x, lat, lon) for x, lat, lon in zip(part[col], part["lat"], part["lon"], strict=True)]
        with ProcessPoolExecutor(4, initializer=F._init, initargs=(base, cells, raw["settings"], None, TRAINED_SOURCES)) as ex:
            return list(zip(ex.map(F.build_stack, jobs, chunksize=20), part["road_like"], strict=True))

    again = pool(build(test, "today")).log_scores(model.recipes.ravel())
    gap = np.abs(again - test["log_score"].to_numpy()).max()
    print(f"changed test photos: {test.groupby('ds').size().to_dict()}, today's map rebuilt, largest gap to the saved scores {gap:.1e}")
    if gap > 1e-3:
        raise SystemExit("the rebuilt map is not today's map")
    if a.dry:
        return

    stays = tune[~tune["changes"]]
    moves = tune[tune["changes"]]
    fixed = build(stays, "today")
    share = np.concatenate([1 / x["ds"].map(tune.groupby("ds").size()).to_numpy() for x in (stays, moves)])
    for v in VIEWS:
        w = pool(fixed + build(moves, v), share).fit(mask=np.concatenate([usable, usable]))
        d[v] = d["log_score"]  # a photo that doesn't change keeps today's score
        d.loc[test.index, v] = pool(build(test, v)).log_scores(w)
        print(v, "scored", flush=True)
    out = {"changed": test.groupby("ds").size().to_dict()}
    for n in DATASETS:
        t = d[(d["half"] == "test") & (d["ds"] == n)]
        g = lambda b, c, t=t: gain(t[b], t[c], t["country"], t["photographer"], tries=2)
        out[n] = {"log_score": {v: float(t[v].mean()) for v in ("log_score", *VIEWS)}, "whole against middle": g("middle", "whole"),
                  "whole against today": g("log_score", "whole"), "more draws alone": g("log_score", "middle")}
    e, r = out["im2gps3k"]["whole against middle"], out["osv5m"]
    out["passes"] = bool(e["gain"] >= MIN_GAIN and e["low"] > 0
                         and min(r[k]["low"] for k in ("whole against middle", "whole against today")) >= -MAX_LOSS)
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
