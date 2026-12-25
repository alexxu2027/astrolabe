"""Does looking at the whole photo help? Scores docs/plan_views.md once, on the tune halves. Sums and ranges only.

Three versions of the fused map, each with its own weights, fitted without the photo's photographer:
  whole    three views of the photo, 256 PLONK draws each
  middle   the middle square with 768 draws: the fair comparison
  today    the middle square with 256 draws, as published

Usage: python scripts/worth_views.py [--dry]     (--dry checks the inputs and scores nothing)
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import fuse as F
import numpy as np
from PIL import Image

from astrolabe.borders import Borders
from astrolabe.countries import CountryLookup
from astrolabe.datasets import BLURRED, DATASETS, ROOT, get
from astrolabe.fusion import FusionModel, Pool, Stack, gated
from astrolabe.keep import gain
from astrolabe.priors.streetclip_prior import StreetCLIPPrior
from astrolabe.sources import MAP_SOURCES, TRAINED_SOURCES, add_trained_clues, load_text_clues, streetclip_clue
from astrolabe.views import average, cropped_away
from astrolabe.worth import folds, load

VIEWS = {"whole": (0, 1, 2), "middle": (0, 3, 4), "today": (0,)}  # columns of the PLONK files; the rest have only 0 to 2
OUT = ROOT / "results" / "views_worth.json"
BAR, HARM = 0.04, 0.01


def read(name: str, ds: str, ids: list) -> dict:
    with np.load(BLURRED / "views" / f"{name}_{ds}.npz", allow_pickle=False) as z:
        if z["ids"].tolist() != ids:
            raise ValueError(f"{name}_{ds}: other photos than the tune half")
        return {k: z[k] for k in z.files if k != "ids"}


def check_middle(ds: str, got: dict, ids: list) -> None:
    """The middle square must give what the published run got from the full photo. PLONK draws at random, so it is left out."""
    for n in ("osv5m_baseline", "geoclip"):
        with np.load(F.CAND / f"{n}{get(ds).tag}.npz", allow_pickle=False) as z:
            at = {str(i): k for k, i in enumerate(z["ids"])}
            old = z["weights"][[at[i] for i in ids]]
        diff = np.abs(np.sort(old, 1) - np.sort(got[n]["weights"][:, 0], 1)).sum(1) / 2
        print(f"{ds} {n}: middle view against the published run, probability moved: median {np.median(diff):.4f}, "
              f"largest {diff.max():.3f}")


def inputs(ds: str, borders: Borders, codes: list) -> dict:
    d = load(ds)
    ids = list(d["ids"])
    got = {n: read(n, ds, ids) for n in ("streetclip", *MAP_SOURCES)}
    check_middle(ds, got, ids)
    import pandas as pd

    sample = pd.read_csv(get(ds).sample, dtype={"id": str}, usecols=["id"])["id"]
    prior = StreetCLIPPrior(CountryLookup(ROOT / "data" / "osv5m" / "test.csv", exclude_ids=sample))
    probs = np.stack([prior.country_probs(got["streetclip"]["emb"][:, v]) for v in range(3)], 1)
    clues = add_trained_clues(load_text_clues(ds, ids, borders), ds, ids, codes)
    jobs = {}
    for version, cols in VIEWS.items():
        jobs[version] = []
        for i in range(len(ids)):
            cands = {}
            for n in MAP_SOURCES:
                z = got[n]
                use = cols if n.startswith("plonk") or version == "whole" else (0,)
                cands[n] = average([(z["lats"][i, c], z["lons"][i, c], z["weights"][i, c]) for c in use])
            p = probs[i].mean(0) if version == "whole" else probs[i, 0]
            jobs[version].append((cands, (streetclip_clue(p, prior.codes), clues[i]), d["lat"][i], d["lon"][i]))
    cut = []
    for p in d["path"]:
        with Image.open(get(ds).images / p) as im:
            cut.append(cropped_away(im.size))
    return {"jobs": jobs, "road": np.asarray(d["road_like"], float), "who": np.asarray(d["photographer"], str),
            "country": np.asarray(d["country"], str), "cut": np.array(cut)}


def scores(stacks: list, road, who, ds, usable) -> np.ndarray:
    """Log score per photo with weights fitted without its photographer; each set counts equally, as in fuse.py."""
    fold, out = folds(who), np.empty(len(stacks))

    def pool(pick):
        n = np.array([np.sum(ds[pick] == ds[i]) for i in pick])
        return Pool([Stack(cells=None, tiers=None, logp=gated(stacks[i][0], road[i]), counts=stacks[i][1], base=None) for i in pick],
                    [stacks[i][2] for i in pick], 1 / n)

    for k in range(5):
        w = pool(np.flatnonzero(fold != k)).fit(mask=np.concatenate([usable, usable]))
        held = np.flatnonzero(fold == k)
        out[held] = pool(held).log_scores(w)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args()
    if OUT.exists():
        raise SystemExit(f"{OUT.name} exists: this has been scored")
    raw = json.loads((ROOT / "results" / "fusion_model.json").read_text(encoding="utf-8"))
    model, borders = FusionModel(raw), Borders()
    cells = borders.cells(raw["res"])
    base = load("osv5m")["base"]
    usable = np.array([raw["settings"][n].get("tune_photos_fired", 10**9) >= 10 for n in model.sources])
    d = {n: inputs(n, borders, list(cells)) for n in DATASETS}
    if a.dry:
        print({n: {v: len(j) for v, j in x["jobs"].items()} for n, x in d.items()})
        return
    ds = np.concatenate([np.full(len(d[n]["who"]), n) for n in DATASETS])
    road, who = (np.concatenate([d[n][k] for n in DATASETS]) for k in ("road", "who"))
    who = np.char.add(np.char.add(ds.astype(str), ":"), who)
    s = {}
    for v in VIEWS:
        with ProcessPoolExecutor(4, initializer=F._init, initargs=(base, cells, raw["settings"], None, TRAINED_SOURCES)) as ex:
            stacks = list(ex.map(F.build_stack, [j for n in DATASETS for j in d[n]["jobs"][v]], chunksize=20))
        s[v] = scores(stacks, road, who, ds, usable)
        print(v, {n: round(float(s[v][ds == n].mean()), 4) for n in DATASETS}, flush=True)
    out = {}
    for n in DATASETS:
        m, x = ds == n, d[n]
        out[n] = {"log_score": {v: float(s[v][m].mean()) for v in VIEWS},
                  "whole against middle": gain(s["middle"][m], s["whole"][m], x["country"], who[m], tries=2),
                  "whole against today": gain(s["today"][m], s["whole"][m], x["country"], who[m], tries=2),
                  "more draws alone": gain(s["today"][m], s["middle"][m], x["country"], who[m], tries=2), "by share cut away": {}}
        for word, lo, hi in (("under 10%", -1, 0.1), ("10 to 30%", 0.1, 0.3), ("over 30%", 0.3, 1)):
            q = (x["cut"] >= lo) & (x["cut"] < hi)
            if q.any():
                out[n]["by share cut away"][word] = {"photos": int(q.sum()), "gain": float((s["whole"][m] - s["middle"][m])[q].mean())}
    g = {n: out[n]["whole against middle"] for n in DATASETS}
    ok = [n for n in DATASETS if g[n]["gain"] >= BAR and g[n]["low"] > 0
          and all(g[o]["low"] >= -HARM for o in DATASETS if o != n)]
    out["passes on"] = ok
    OUT.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
