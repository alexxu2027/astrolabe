"""Save today's fused maps for the tune photos, for astrolabe.worth. Local only. Rerun after any change to the fused model.

Usage: uv run python scripts/worth_maps.py
"""

import json
import pickle
from concurrent.futures import ProcessPoolExecutor

import fuse as F
import numpy as np
import pandas as pd

from astrolabe.borders import Borders
from astrolabe.countries import CountryLookup
from astrolabe.datasets import BLURRED, DATASETS, ROOT, get
from astrolabe.fusion import CountryTable, FusionModel, fuse, stack, zero_shot_feature
from astrolabe.halves import photographers, tune_mask
from astrolabe.hexmap import Base
from astrolabe.priors.streetclip_prior import StreetCLIPPrior
from astrolabe.sources import (
    EVERYDAY_PROMPTS,
    MAP_SOURCES,
    ROAD_PROMPTS,
    TRAINED_SOURCES,
    add_trained_clues,
    load_text_clues,
    streetclip_clue,
)
from astrolabe.views import whole_inputs
from astrolabe.worth import CACHE


def one(job):
    return fuse(stack(F._maps(job)), job[4])


def main() -> None:
    raw = json.loads((ROOT / "results" / "fusion_model.json").read_text(encoding="utf-8"))
    model, borders = FusionModel(raw), Borders()
    cells = borders.cells(raw["res"])
    base, table = Base(raw["res"], frozenset().union(*cells.values()), sea_share=raw["sea_share"]), CountryTable(cells)
    CACHE.mkdir(parents=True, exist_ok=True)
    for name in DATASETS:
        ds = get(name)
        s = pd.read_csv(ds.sample, dtype={"id": str}, keep_default_na=False)
        s = s.assign(latitude=s["latitude"].astype(float), longitude=s["longitude"].astype(float), photographer=photographers(s))
        t = s[tune_mask(s)].reset_index(drop=True)
        ids, cands = t["id"].tolist(), {}
        for n in MAP_SOURCES:
            with np.load(F.CAND / f"{n}{ds.tag}.npz", allow_pickle=False) as z:
                at = {str(i): k for k, i in enumerate(z["ids"])}
                idx = [at[i] for i in ids]
                cands[n] = tuple(z[k][idx] for k in ("lats", "lons", "weights"))
        prior = StreetCLIPPrior(CountryLookup(ROOT / "data" / "osv5m" / "test.csv", exclude_ids=s["id"]))
        prior.encoder.load_cache(F.CACHE / f"streetclip_{ds.sample.stem}.npz")
        emb = np.stack([prior.encoder.cache[i][1] for i in ids])
        guesses = [streetclip_clue(row, prior.codes) for row in prior.country_probs(emb)]
        text = prior.encoder.encode_text(ROAD_PROMPTS + EVERYDAY_PROMPTS)
        g = model.road_likeness(zero_shot_feature(emb, text[:len(ROAD_PROMPTS)], text[len(ROAD_PROMPTS):]))
        clues = add_trained_clues(load_text_clues(name, ids, borders), name, ids, list(cells))
        whole = whole_inputs(name, [x for x, y in zip(ids, g) if model.reads_whole(y)], prior)
        places = [whole[x][0] if x in whole else {n: tuple(v[i] for v in cands[n]) for n in MAP_SOURCES} for i, x in enumerate(ids)]
        guesses = [streetclip_clue(whole[x][1], prior.codes) if x in whole else c for x, c in zip(ids, guesses)]
        jobs = [(places[i], (guesses[i], clues[i]), t.latitude[i], t.longitude[i],
                 model.weights_for(g[i])) for i in range(len(t))]
        with ProcessPoolExecutor(4, initializer=F._init, initargs=(base, cells, raw["settings"], table, TRAINED_SOURCES)) as ex:
            maps = list(ex.map(one, jobs, chunksize=10))
        saved = pd.read_csv(BLURRED / f"fused_scores_{name}.csv", dtype={"id": str}).set_index("id")["log_score"].loc[ids]
        got = np.log([m.prob_at(a, b) for m, a, b in zip(maps, t.latitude, t.longitude)])
        gap = np.abs(got - saved.to_numpy()).max()
        assert gap < 1e-3, f"{name}: the maps don't match the saved scores (gap {gap:.4f}); rerun scripts/fuse.py first"
        out = {"ids": ids, "lat": t.latitude.to_numpy(), "lon": t.longitude.to_numpy(), "path": t["path"].tolist(),
               "country": np.array(borders.country_of(t.latitude, t.longitude)), "photographer": t["photographer"].to_numpy(),
               "road_like": g, "maps": maps, "base": base, "cells": cells}
        with open(CACHE / f"{name}.pkl", "wb") as f:
            pickle.dump(out, f)
        print(f"{name}: {len(ids)} tune photos, largest gap to the saved scores {gap:.1e}")


if __name__ == "__main__":
    main()
