"""Phase 3c: fuse every source's map into one, tune the weights, and score it.

Sources:
  plonk, plonk_yfcc, osv5m_baseline, geoclip   maps from their candidates
                                               (scripts/build_candidates.py)
  streetclip                                   a country clue: StreetCLIP's
                                               zero-shot country probabilities,
                                               each spread over that country's cells

One system for both kinds of photo. The product won't know whether a photo
was taken from a road, so each source gets one map setting and the fusion one
set of weights, chosen on the tune halves of both test sets together (each
set counting equally). Everything reported comes from the test halves.

For comparison, the script also fits weights on each test set alone: the gap
between that and the one-system weights is what a perfect "road photo or
not" switch could add. And it drops each source in turn to show what each adds.

Clearly everyday photos (the switch under 0.1) are read as three squares, so the
models see all of the photo and not only its middle (docs/plan_views_everyday.md).
They have weights of their own; every other photo keeps the map above. That is the
published map ("published" in the metrics). scripts/view_candidates.py must have run
for both halves first. The comparisons (each source alone, without each source, the
other switches) are all made on the middle squares.

All maps use the land background (results/map_settings*_land.json).
Country accuracy here uses real borders for the truth on both test sets
(OSV-5M's own labels follow the nearest named place; see borders.py).

Writes results/fusion_comparison.md, fusion_metrics.json, fusion_model.json (everything
needed at run time; see fusion.FusionModel) and fusion_examples.md (explanations for a few OSV-5M road photos; no
per-photo Im2GPS3k output is written, as those photos are not ours to show).

Our own driving-side clue is one of the sources. With --without drive_side it is
left out and everything is written to results/without_drive_side/ instead, so
the two can be compared (scripts/judge_clue.py). A clue that isn't in use yet is
tried with --with, which writes to results/with_<clue>/ and changes nothing else.

Usage: uv run python scripts/fuse.py [--workers 4] [--without drive_side | --with everyday]
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h3
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from score_maps import BACKGROUNDS  # noqa: E402

from astrolabe.borders import Borders  # noqa: E402
from astrolabe.datasets import CACHE  # noqa: E402
from astrolabe.datasets import CANDIDATES as CAND  # noqa: E402
from astrolabe.fusion import CountryTable, Gate, Pool, Stack, blend, compact, country_map, explain, fuse, gated, stack  # noqa: E402
from astrolabe.geo import haversine_km  # noqa: E402
from astrolabe.halves import photographers, tune_mask  # noqa: E402
from astrolabe.hexmap import Base, cell_area_km2, num_cells  # noqa: E402
from astrolabe.sources import (  # noqa: E402
    CLUE_MASS,
    CLUE_MAX,
    EVERYDAY_ONLY,
    EVERYDAY_PROMPTS,
    IMAGE_SOURCES,
    LABELS,
    MAP_SOURCES,
    PLACE_BANDWIDTH_KM,
    ROAD_PROMPTS,
    SOURCES,
    TEXT_SOURCES,
    TRAINED_LOADERS,
    TRAINED_SOURCES,
    add_trained_clues,
    describe_text,
    load_text_clues,
    source_maps,
    streetclip_clue,
    text_map,
    use_trained,
)
from astrolabe.views import EVERYDAY_BELOW, whole_inputs  # noqa: E402

RESULTS = ROOT / "results"
OUT = RESULTS  # where this run writes; changed by --without
RES = 3
DATASETS = ["osv5m", "im2gps3k"]


# ---------- per-photo work (runs in worker processes) ----------

_G: dict = {}


def _init(base, country_cells, settings, table=None, trained=()):
    use_trained(list(trained))  # each worker process has its own source list
    _G.update(base=base, cc=country_cells, settings=settings, table=table)


def _maps(job) -> list:
    """Every source's map for one photo, with the chosen settings (None for a text clue that didn't fire)."""
    cands, (clue, text) = job[0], job[1]
    return source_maps(cands, clue, text, _G["settings"], _G["base"], _G["cc"])


def build_stack(job):
    """Only what weight tuning needs: log probabilities (float32), row counts, the true row."""
    tlat, tlon = job[2], job[3]
    st = stack(_maps(job))
    return compact(st.logp.astype(np.float32), st.counts, st.row_of(h3.latlng_to_cell(tlat, tlon, RES)))


def score_photo(job):
    """Per-photo numbers for every weight set in job[4] (rebuilt here so the maps never leave the worker)."""
    tlat, tlon, weight_sets, want_explain = job[2], job[3], job[4], job[5]
    st = stack(_maps(job))
    table = _G["table"]
    out = []
    for w in weight_sets:
        m = fuse(st, w)
        blat, blon = m.top
        country, conf = table.top(m)
        out.append({"p": m.prob_at(tlat, tlon), "rank": m.rank_of(tlat, tlon),
                    "c50": m.contains(tlat, tlon, 0.5), "c90": m.contains(tlat, tlon, 0.9),
                    "n50": m.region(0.5)[0], "n90": m.region(0.9)[0],
                    "miss": float(haversine_km(tlat, tlon, blat, blon)), "country": country, "conf": conf})
    if want_explain:
        w = weight_sets[want_explain - 1]
        fm = fuse(st, w)
        top_cell = str(fm.cells[0])
        push = explain(st, w, top_cell)
        per = []
        for k, name in enumerate(SOURCES):
            if not st.active[k]:
                continue  # a text clue that didn't fire
            wk = np.zeros(len(SOURCES))
            wk[k] = 1.0
            sc, sp = table.top(fuse(st, wk))
            per.append({"source": name, "weight": float(w[k]), "push": float(push[k]), "own_top_country": sc,
                        "own_conf": sp})
        out.append(per)
    return out


def clue_true_prob(job):
    """q (a clue's explicit probability on the true cell, with no background) and v (the background value there)."""
    name, clue, tlat, tlon = job
    base = _G["base"]
    m = (country_map(clue, _G["cc"], background=0.0, base=base) if name == "streetclip"
         else text_map(name, clue, 0.0, base, _G["cc"]))
    cell = h3.latlng_to_cell(tlat, tlon, RES)
    hit = np.flatnonzero(m.cells == cell)
    return (float(m.probs[hit[0]]) if hit.size else 0.0), base.tiers[base.tier_of(cell)][0]


# ---------- scoring a set of fused maps ----------

def summarize(rows: list[dict], truth: pd.DataFrame) -> dict:
    """Test-half measures from per-photo numbers (see score_photo)."""
    area = cell_area_km2(RES)
    p = np.array([r["p"] for r in rows])
    ranks = np.array([r["rank"] for r in rows])
    out = {"log_score": float(np.mean(np.log(p))),
           "times_blind": float(np.exp(np.mean(np.log(p)) + np.log(num_cells(RES)))),
           "top1": float(np.mean(ranks <= 1)), "top10": float(np.mean(ranks <= 10)),
           "best_cell_median_miss_km": float(np.median([r["miss"] for r in rows]))}
    for mass in (50, 90):
        out[f"cover{mass}"] = float(np.mean([r[f"c{mass}"] for r in rows]))
        out[f"area{mass}_km2"] = float(np.median([r[f"n{mass}"] for r in rows]) * area)
    ok = np.array([r["country"] == t for r, t in zip(rows, truth.border_country)])
    conf = np.array([r["conf"] for r in rows])
    out["country_accuracy"] = float(ok.mean())
    # How often the top country is right when the map is confident, for a future "not sure" answer.
    out["country_by_confidence"] = [
        {"min_conf": lo, "share_of_photos": float(np.mean(conf >= lo)),
         "accuracy": float(ok[conf >= lo].mean()) if np.any(conf >= lo) else None}
        for lo in (0.0, 0.5, 0.8, 0.95)]
    return out


def text_clue_stats(texts: list, truth: pd.DataFrame) -> dict:
    """Per clue: share of photos where it fires, and how often its top country is the true one then."""
    out = {}
    for name in TEXT_SOURCES:
        fired, right = 0, 0
        for x, true_c in zip(texts, truth.border_country):
            c = (x or {}).get(name)
            if c is None:
                continue
            fired += 1
            # A likelihood clue "fits" when the true country is one where that text is common (>= 30%
            # of people); Chinese characters fit China, Taiwan and Singapore alike, so a single top
            # country is the wrong test. Place names: the most populous matched town's country.
            right += (c["top_country"] == true_c) if name == "place" else c["lik"].get(true_c, 0.0) >= 0.3
        out[name] = {"n": fired, "fires": fired / max(len(texts), 1),
                     "fits_truth": right / fired if fired else None}
    return out


def balanced_acc(g, y) -> float:
    return float(0.5 * (np.mean(g[y == 1] > 0.5) + np.mean(g[y == 0] <= 0.5)))


def _folds(who, k: int = 5) -> np.ndarray:
    """A fold per photo, with all of a photographer's photos in the same one."""
    names, idx = np.unique(np.asarray(who), return_inverse=True)
    return (np.random.default_rng(0).permutation(len(names)) % k)[idx]


def out_of_fold(x, y, l2, normalize, who) -> np.ndarray:
    """Switch outputs for each tune photo from a switch fitted without its photographer (5 folds)."""
    f = _folds(who)
    g = np.empty(len(y))
    for k in range(5):
        g[f == k] = Gate.fit(x[f != k], y[f != k], l2=l2, normalize=normalize).prob(x[f == k])
    return g


def pick_l2(x, y, normalize, who) -> float:
    """Penalty with the best balanced 5-fold log loss on the tune photos."""
    def loss(l2):
        g = np.clip(out_of_fold(x, y, l2, normalize, who), 1e-6, 1 - 1e-6)
        ll = -(y * np.log(g) + (1 - y) * np.log(1 - g))
        return 0.5 * (ll[y == 1].mean() + ll[y == 0].mean())
    return min([1.0, 10.0, 100.0, 1000.0, 10000.0], key=loss)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="photos per test set, for a quick trial")
    one = ap.add_mutually_exclusive_group()
    one.add_argument("--without", choices=list(TRAINED_SOURCES), default=None, help="leave out a clue of ours and write elsewhere")
    one.add_argument("--with", dest="extra", choices=[c for c in TRAINED_LOADERS if c not in TRAINED_SOURCES], default=None,
                     help="try a clue of ours that isn't in use and write elsewhere")
    args = ap.parse_args()
    variant = f"without_{args.without}" if args.without else f"with_{args.extra}" if args.extra else ""
    global OUT
    if args.without:
        use_trained([c for c in TRAINED_SOURCES if c != args.without])
    if args.extra:
        use_trained([*TRAINED_SOURCES, args.extra])
    if variant:
        OUT = RESULTS / variant
    OUT.mkdir(parents=True, exist_ok=True)

    from astrolabe.countries import CountryLookup
    from astrolabe.datasets import get
    from astrolabe.priors.streetclip_prior import StreetCLIPPrior

    borders = Borders()
    country_cells = borders.cells(RES)
    base = Base(RES, frozenset().union(*country_cells.values()), sea_share=0.02)
    table = CountryTable(country_cells)

    # 1. One map setting per image model: the best average of the two test sets' tune-half log scores.
    settings = {}
    grids = {ds: json.loads((RESULTS / f"maps_metrics{get(ds).tag}_land.json").read_text()) for ds in DATASETS}
    for name in MAP_SOURCES:
        by_key = {}
        for ds in DATASETS:
            for g in grids[ds][name]["grid"]:
                by_key.setdefault((g["bandwidth_km"], g["background"]), []).append(g["tune_log_score"])
        (bw, b), _ = max(by_key.items(), key=lambda kv: np.mean(kv[1]))
        settings[name] = {"bandwidth_km": bw, "background": b}

    # 2. Load each test set: truth, candidates, StreetCLIP country probabilities.
    data = {}
    for ds_name in DATASETS:
        ds = get(ds_name)
        sample = pd.read_csv(ds.sample, dtype={"id": str})
        # dict(...) reads each array once; indexing the lazy NpzFile re-reads (and keeps) a full copy per access.
        cands = {n: dict(np.load(CAND / f"{n}{ds.tag}.npz", allow_pickle=False)) for n in MAP_SOURCES}
        ids = [str(i) for i in cands["plonk"]["ids"]]
        for n in MAP_SOURCES:
            assert [str(i) for i in cands[n]["ids"]] == ids, f"{n}{ds.tag}: photo order differs"
        sample = sample.assign(tune=tune_mask(sample), photographer=photographers(sample))
        truth = sample.set_index("id").loc[ids].reset_index()
        truth["border_country"] = borders.country_of(truth.latitude, truth.longitude)

        prior = StreetCLIPPrior(CountryLookup(ROOT / "data" / "osv5m" / "test.csv", exclude_ids=sample["id"]))
        prior.encoder.load_cache(CACHE / f"streetclip_{ds.sample.stem}.npz")
        emb = np.stack([prior.encoder.cache[i][1] for i in ids])
        cp = prior.country_probs(emb)
        missing = sorted(set(prior.codes) - set(country_cells))
        if missing:
            print(f"{ds_name}: StreetCLIP countries with no cells (dropped): {missing}")
        clues = [streetclip_clue(row, prior.codes) for row in cp]

        if args.limit:
            take = slice(0, args.limit)
            truth, clues = truth.iloc[take].reset_index(drop=True), clues[take]
            ids = ids[take]
        cand_lists = [{n: (cands[n]["lats"][i], cands[n]["lons"][i], cands[n]["weights"][i]) for n in MAP_SOURCES}
                      for i in range(len(ids))]
        if args.limit:
            emb = emb[take]
        # Zero-shot "road photo" score: similarity to road prompts minus similarity to everyday prompts.
        text = prior.encoder.encode_text(ROAD_PROMPTS + EVERYDAY_PROMPTS)
        text /= np.linalg.norm(text, axis=1, keepdims=True)
        e = emb / np.linalg.norm(emb, axis=1, keepdims=True)
        sims = e @ text.T
        zs = sims[:, :len(ROAD_PROMPTS)].mean(axis=1) - sims[:, len(ROAD_PROMPTS):].mean(axis=1)
        text = load_text_clues(ds_name, list(truth.id), borders)
        text = add_trained_clues(text, ds_name, list(truth.id), list(country_cells))
        data[ds_name] = {"truth": truth, "clues": clues, "cands": cand_lists, "ds": ds, "emb": emb, "zs": zs,
                         "text": text, "prior": prior}
        del prior, emb

    # The switch is fitted here, not in step 5, because it decides which photos are read whole.
    tune_x = {d: data[d]["truth"]["tune"].to_numpy() for d in DATASETS}
    X = {"learned": np.concatenate([data[d]["emb"][tune_x[d]] for d in DATASETS]),
         "zero-shot": np.concatenate([data[d]["zs"][tune_x[d]] for d in DATASETS])[:, None]}
    y = np.concatenate([np.full(tune_x[d].sum(), 1.0 if d == "osv5m" else 0.0) for d in DATASETS])
    who = np.concatenate([data[d]["truth"]["photographer"].to_numpy()[tune_x[d]] for d in DATASETS])
    gates, g_tune = {}, {}
    for name, x in X.items():
        norm = name == "learned"
        l2 = pick_l2(x, y, norm, who) if norm else 1e-3
        g_tune[name] = out_of_fold(x, y, l2, norm, who)
        gates[name] = Gate.fit(x, y, l2=l2, normalize=norm)
        print(f"switch {name}: l2 {l2}, tune out-of-fold balanced accuracy {balanced_acc(g_tune[name], y):.3f}")
    g_tune["constant"] = np.full(len(y), 0.5)

    # The published inputs: three squares for clearly everyday photos, today's for the rest.
    for d in DATASETS:
        t = data[d]["truth"]
        g = data[d]["g"] = gates["zero-shot"].prob(data[d]["zs"][:, None])
        prior = data[d].pop("prior")
        whole = whole_inputs(d, list(t.id[g < EVERYDAY_BELOW]), prior)
        data[d]["whole"] = {i: (whole[x][0], (streetclip_clue(whole[x][1], prior.codes), data[d]["text"][i]))
                            for i, x in enumerate(t.id) if x in whole}
        print(f"{d}: {len(whole)} photos read whole, {sum(~t['tune'].iloc[list(data[d]['whole'])])} of them in the test half")
        del prior, whole

    # StreetCLIP is no longer needed: free it before the worker processes start.
    import gc

    import torch

    from astrolabe.encoders import StreetCLIPEncoder
    StreetCLIPEncoder._shared = None
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Backgrounds for StreetCLIP and each text clue: the best average tune log score over the
    # two test sets, on the photos where the clue fired.
    def payloads(d, name):
        if name == "streetclip":
            return data[d]["clues"]
        return [(x or {}).get(name) for x in data[d]["text"]]

    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(base, country_cells, settings, None, TRAINED_SOURCES)) as ex:
        for name in ["streetclip"] + TEXT_SOURCES + TRAINED_SOURCES:
            if name == "everyday":  # comes as a finished map, with a background of its own
                settings[name] = {"background": "its own"}
                continue
            per_d = {}
            for d in DATASETS:
                t = data[d]["truth"]
                pick = [i for i, c in enumerate(payloads(d, name)) if c is not None and t["tune"][i]]
                jobs = [(name, payloads(d, name)[i], t.latitude[i], t.longitude[i]) for i in pick]
                per_d[d] = np.array(list(ex.map(clue_true_prob, jobs, chunksize=50))) if jobs else np.zeros((0, 2))
            n_fired = sum(len(v) for v in per_d.values())

            def clue_score(b, per_d=per_d):
                return np.mean([np.mean(np.log((1 - b) * v[:, 0] + b * v[:, 1])) for v in per_d.values() if len(v)])

            settings[name] = {"background": max(BACKGROUNDS, key=clue_score) if n_fired else 0.1,
                              "tune_photos_fired": int(n_fired)}
    settings["streetclip"].update(clue_mass=CLUE_MASS, clue_max_countries=CLUE_MAX)
    settings["place"]["bandwidth_km"] = PLACE_BANDWIDTH_KM
    # A source that never fired on a tune photo can't be weighted: it is fixed at 0.
    usable = np.array([settings[n].get("tune_photos_fired", 10**9) >= 10 for n in SOURCES])
    both = np.concatenate([usable & ~np.isin(SOURCES, list(EVERYDAY_ONLY)), usable])  # road recipe, everyday recipe
    print("settings:", json.dumps(settings))

    # 4. Stacks for every photo.
    stacks, published = {}, {}  # published: the same, with the three squares where the photo is read whole
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(base, country_cells, settings, None, TRAINED_SOURCES)) as ex:
        for d in DATASETS:
            t = data[d]["truth"]
            jobs = list(zip(data[d]["cands"], zip(data[d]["clues"], data[d]["text"]), t.latitude, t.longitude))
            stacks[d] = list(ex.map(build_stack, jobs, chunksize=20))
            w = data[d]["whole"]
            whole_jobs = [(*w[i], t.latitude[i], t.longitude[i]) for i in w]
            published[d] = stacks[d].copy()
            for i, s in zip(w, ex.map(build_stack, whole_jobs, chunksize=20), strict=True):
                published[d][i] = s
            print(f"{d}: {len(jobs)} stacks, median {np.median([len(c) for _, c, _ in stacks[d]]):.0f} rows")

    def pool(ds_list, part):
        sts, rows, a = [], [], []
        for d in ds_list:
            t = data[d]["truth"]["tune"].to_numpy()
            pick = [i for i in range(len(t)) if t[i] == (part == "tune")]
            sts += [Stack(cells=None, tiers=None, logp=stacks[d][i][0], counts=stacks[d][i][1], base=base)
                    for i in pick]
            rows += [stacks[d][i][2] for i in pick]
            a += [1.0 / len(pick)] * len(pick)  # each test set counts equally
        return Pool(sts, rows, a)

    # 5. Weights.
    K = len(SOURCES)
    tune_both = pool(DATASETS, "tune")
    weights = {"one system": tune_both.fit(mask=usable)}
    for d in DATASETS:
        weights[f"tuned on {d} only"] = pool([d], "tune").fit(mask=usable)
    print({k: np.round(v, 3).tolist() for k, v in weights.items()})
    one_obj = -tune_both.objective(weights["one system"])[0]
    del tune_both  # large

    # 5b. The road-photo switch. Two versions: a classifier on the StreetCLIP embedding, and a
    # zero-shot one from text prompts (2 numbers, so it can't learn camera quirks of the test sets).
    # The recipes are fitted on out-of-fold switch outputs, so they don't over-trust the switch.
    # (Fitted after step 2.)
    def gated_pool(g_all):
        sts, rows, a, at = [], [], [], 0
        for d in DATASETS:
            pick = np.flatnonzero(tune_x[d])
            for i in pick:
                lp, cnt, row = stacks[d][i]
                sts.append(Stack(cells=None, tiers=None, logp=gated(lp, g_all[at]), counts=cnt, base=base))
                rows.append(row)
                at += 1
            a += [1.0 / len(pick)] * len(pick)
        return Pool(sts, rows, a)

    recipes, tune_obj = {}, {}
    for name in ["learned", "zero-shot", "constant"]:
        gp = gated_pool(g_tune[name])
        r = gp.fit(mask=both)
        recipes[name] = r.reshape(2, K)
        tune_obj[name] = -gp.objective(r)[0]
        del gp
    print(f"tune log score: one system {one_obj:.4f}, constant switch {tune_obj['constant']:.4f} (should match), "
          f"learned {tune_obj['learned']:.4f}, zero-shot {tune_obj['zero-shot']:.4f}")
    # The zero-shot switch is used even though the learned one scores ~1% higher on the tune halves.
    # Checked by eye (2026-12-10): the learned switch recognises the test sets, not the scene. It called a
    # road shot from a car in the everyday set 4% road-like, and road-set photos of a colonnade and a lake
    # road photos. The zero-shot switch (two text prompts, 2 fitted numbers) can't learn camera or
    # compression quirks, and got all of those right. Real uploads won't come from either test set.
    chosen = "zero-shot"
    # Weights for the photos read whole. Fitted on every tune photo with its published inputs, as judged on
    # 2026-12-25 (scripts/judge_views.py); only photos under the cutoff use them.
    sts, rows, a = [], [], []
    for d in DATASETS:
        pick = np.flatnonzero(tune_x[d])
        sts += [Stack(cells=None, tiers=None, logp=gated(published[d][i][0], data[d]["g"][i]), counts=published[d][i][1], base=base)
                for i in pick]
        rows += [published[d][i][2] for i in pick]
        a += [1.0 / len(pick)] * len(pick)
    recipes["whole photo"] = Pool(sts, rows, a).fit(mask=both).reshape(2, K)
    del sts, rows
    best = max(["learned", "zero-shot"], key=lambda n: tune_obj[n])
    print("chosen switch:", chosen, f"(by design; {best} is best by tune score)")
    # What each source adds to the switched system: drop it from both recipes and refit.
    gp = gated_pool(g_tune[chosen])
    ablations = {}
    groups = {n: [k] for k, n in enumerate(SOURCES) if usable[k]}
    groups["all text clues"] = [k for k, n in enumerate(SOURCES) if n in TEXT_SOURCES]
    for name, ks in groups.items():
        mask = both.copy()
        mask[ks] = False
        mask[[K + k for k in ks]] = False
        ablations[name] = gp.fit(mask=mask)
    del gp

    # 6. Score on the test halves (in workers; only small per-photo numbers come back).
    report = {"settings": settings, "weights": {k: dict(zip(SOURCES, map(float, v))) for k, v in weights.items()},
              "datasets": {}}
    examples = []
    n_img = len(IMAGE_SOURCES)
    eye = [np.eye(K)[k] for k in range(n_img)]  # each image source alone (text clues alone are mostly flat)
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(base, country_cells, settings, table, TRAINED_SOURCES)) as ex:
        for d in DATASETS:
            t = data[d]["truth"]
            test_idx = np.flatnonzero(~t["tune"].to_numpy())
            tt = t.iloc[test_idx].reset_index(drop=True)
            g_test = {"learned": gates["learned"].prob(data[d]["emb"][test_idx]),
                      "zero-shot": gates["zero-shot"].prob(data[d]["zs"][test_idx][:, None])}
            g_test["hard"] = (g_test[chosen] > 0.5).astype(float)
            truth_road = 1.0 if d == "osv5m" else 0.0
            report.setdefault("switch", {})[d] = {
                n: {"mean_g": float(np.mean(g)), "right_side": float(np.mean((g > 0.5) == (truth_road == 1.0)))}
                for n, g in g_test.items() if n != "hard"}
            # Local only (data/ is gitignored): per-photo switch values, for checking by eye.
            pd.DataFrame({"id": tt.id, "path": tt.path, "g_learned": g_test["learned"], "g_zero_shot": g_test["zero-shot"]}
                         ).to_csv(CAND.parent / f"switch_scores_{d}.csv", index=False)
            base_sets = eye + [weights["one system"], weights[f"tuned on {d} only"]]
            # A few explained answers on road photos (OSV-5M images are CC-BY-SA; Im2GPS3k are not ours to show).
            shown = set(np.random.default_rng(3).choice(test_idx, size=min(8, len(test_idx)), replace=False)) \
                if d == "osv5m" else set()
            variants = ["learned", "zero-shot", "hard"]
            jobs = []
            for j, i in enumerate(test_idx):
                wsets = base_sets + [blend(recipes[chosen if v == "hard" else v], g_test[v][j]) for v in variants]
                # explain the chosen switched system (index of its weight set, 1-based)
                jobs.append((data[d]["cands"][i], (data[d]["clues"][i], data[d]["text"][i]), t.latitude[i],
                             t.longitude[i], wsets, n_img + 3 + variants.index(chosen) if i in shown else 0))
            per = list(ex.map(score_photo, jobs, chunksize=10))
            res = {name: summarize([r[k] for r in per], tt) for k, name in enumerate(IMAGE_SOURCES)}
            res["fused"] = summarize([r[n_img] for r in per], tt)
            res["fused, tuned on this set"] = summarize([r[n_img + 1] for r in per], tt)
            for v_i, v in enumerate(variants):
                res[f"switch: {v}"] = summarize([r[n_img + 2 + v_i] for r in per], tt)
            test_pool = Pool([Stack(cells=None, tiers=None, logp=gated(stacks[d][i][0], g_test[chosen][j]),
                                    counts=stacks[d][i][1], base=base) for j, i in enumerate(test_idx)],
                             [stacks[d][i][2] for i in test_idx])
            # Local only: each photo's score and confidence, for judging clues (docs/clue_rule.md)
            # and for deciding when to say "not sure" (scripts/confidence.py).
            tune_idx = np.flatnonzero(tune_x[d])
            g_t = gates[chosen].prob(data[d]["zs"][tune_idx][:, None] if chosen == "zero-shot" else data[d]["emb"][tune_idx])
            tune_jobs = [(data[d]["cands"][i], (data[d]["clues"][i], data[d]["text"][i]), t.latitude[i], t.longitude[i],
                          [blend(recipes[chosen], g_t[j])], 0) for j, i in enumerate(tune_idx)]
            tune_rows = [r[0] for r in ex.map(score_photo, tune_jobs, chunksize=10)]
            test_rows = [r[n_img + 2 + variants.index(chosen)] for r in per]
            # The published map: photos read whole get their own maps and weights, the rest are as above.
            w = data[d]["whole"]
            whole_jobs = [(*w[i], t.latitude[i], t.longitude[i], [blend(recipes["whole photo"], data[d]["g"][i])], int(i in shown))
                          for i in w]
            whole_rows = dict(zip(w, ex.map(score_photo, whole_jobs, chunksize=10), strict=True))
            tune_rows = [whole_rows[i][0] if i in w else r for i, r in zip(tune_idx, tune_rows, strict=True)]
            test_rows = [whole_rows[i][0] if i in w else r for i, r in zip(test_idx, test_rows, strict=True)]
            res["published"] = summarize(test_rows, tt)
            res["read_whole"] = {"photos": int(sum(i in w for i in test_idx)), "of": len(test_idx)}
            pd.concat([pd.DataFrame({"id": t.id[idx].to_numpy(), "half": half, "country": t.border_country[idx].to_numpy(),
                                     "photographer": t.photographer[idx].to_numpy(),
                                     "road_like": g, "log_score": [np.log(r["p"]) for r in rows],
                                     "guess": [r["country"] for r in rows], "conf": [r["conf"] for r in rows]})
                       for half, idx, g, rows in (("tune", tune_idx, g_t, tune_rows),
                                                  ("test", test_idx, g_test[chosen], test_rows))]
                      ).to_csv(CAND.parent / f"fused_scores{'_' + variant if variant else ''}_{d}.csv", index=False)
            drop = {}
            for name, w in ablations.items():
                ls = float(np.mean(test_pool.log_scores(w)))
                drop[name] = {"log_score": ls, "times_blind": float(np.exp(ls + np.log(num_cells(RES))))}
            res["without each source"] = drop
            # Photos where any text clue fired: the switched system with and without the text clues.
            fired = np.array([any((data[d]["text"][i] or {}).get(n) is not None for n in TEXT_SOURCES)
                              for i in test_idx])
            if fired.any():
                full = test_pool.log_scores(np.concatenate([recipes[chosen][0], recipes[chosen][1]]))
                no_text = test_pool.log_scores(ablations["all text clues"])
                res["text_fired_subset"] = {
                    "share_of_photos": float(fired.mean()),
                    "times_blind_with_text": float(np.exp(full[fired].mean() + np.log(num_cells(RES)))),
                    "times_blind_without_text": float(np.exp(no_text[fired].mean() + np.log(num_cells(RES))))}
            res["text_clues"] = text_clue_stats([data[d]["text"][i] for i in range(len(t))], t)
            report["datasets"][d] = res
            print(d, "fused x blind:", round(res["fused"]["times_blind"]))
            for j, i in enumerate(test_idx):
                if i in shown:
                    r = test_rows[j]
                    examples.append({"id": t.id[i], "true_country": t.border_country[i], "country": r["country"],
                                     "conf": r["conf"], "miss_km": r["miss"], "sources": (whole_rows[i] if i in w else per[j])[-1],
                                     "road_like": float(g_test[chosen][j]),
                                     "text": describe_text(data[d]["text"][i])})

    RESULTS.mkdir(exist_ok=True)
    report["switch_choice"] = {"chosen": chosen, "tune_log_score": tune_obj, "one_system_tune_log_score": one_obj}
    report["recipes"] = {n: {"road": dict(zip(SOURCES, map(float, r[0]))), "everyday": dict(zip(SOURCES, map(float, r[1])))}
                         for n, r in recipes.items()}
    (OUT / "fusion_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    model = {"res": RES, "base": "land", "sea_share": 0.02, "sources": SOURCES, "settings": settings,
             "switch": chosen, "recipes": {"road": recipes[chosen][0].tolist(), "everyday": recipes[chosen][1].tolist()},
             "whole": {"below": EVERYDAY_BELOW, "recipes": {"road": recipes["whole photo"][0].tolist(),
                                                            "everyday": recipes["whole photo"][1].tolist()}},
             "gate": gates[chosen].to_json(),
             "gate_input": "StreetCLIP image embedding" if chosen == "learned" else
             {"feature": "mean cosine to road prompts minus mean cosine to everyday prompts",
              "road_prompts": ROAD_PROMPTS, "everyday_prompts": EVERYDAY_PROMPTS}}
    (OUT / "fusion_model.json").write_text(json.dumps(model), encoding="utf-8")
    write_report(report, examples)


def write_report(report: dict, examples: list) -> None:
    from astrolabe.countries import country_name

    chosen = report["switch_choice"]["chosen"]
    rc = report["recipes"][chosen]
    read = [(report["datasets"][d]["read_whole"], n) for d, n in (("osv5m", "road"), ("im2gps3k", "everyday"))]
    lines = ["# Fusion (Phase 3c)", "",
             "All sources' maps combined by a weighted log-pool (see `src/astrolabe/fusion.py`). One set of map "
             "settings for both kinds of photo. The weights either are one fixed set (\"one system\") or are "
             "blended per photo by a road-photo switch: weights = g x road recipe + (1 - g) x everyday recipe, "
             "where g is the switch's probability that the photo looks like a road photo. Everything is chosen on "
             "the tune halves of both test sets (each counting equally); every number below is from the test "
             "halves. Land background. Right country uses real borders for the truth on both sets.", "",
             f"**The published map** also reads clearly everyday photos (g under {EVERYDAY_BELOW}) as three squares instead of the "
             "middle one, with weights of their own (docs/plan_views_everyday.md): "
             + " and ".join(f"{r['photos']:,} of {r['of']:,} {n} test photos" for r, n in read)
             + ". Every other row and comparison below uses the middle square only.", "",
             f"Switch used: **{chosen}** ({'a classifier on the StreetCLIP image embedding' if chosen == 'learned' else 'zero-shot: StreetCLIP similarity to road prompts minus everyday prompts, with 2 fitted numbers'}). "  # noqa: E501
             "The learned switch scores slightly higher here but, checked by eye, recognises the two test sets "
             "(camera, compression) rather than the scene, so it would misjudge real uploads; see HANDOFF.md. "
             "Tune-half log score: " + ", ".join(
                 f"{n} {v:.3f}" for n, v in report["switch_choice"]["tune_log_score"].items())
             + f", one system {report['switch_choice']['one_system_tune_log_score']:.3f} "
             "(a constant switch must equal the one system).", "",
             "## Weights", "", "| Source | Map setting | One system | Road recipe | Everyday recipe | "
             "Everyday recipe, whole photo | Tuned on road photos only | Tuned on everyday photos only |",
             "|---|---|---|---|---|---|---|---|"]
    for name in SOURCES:
        s = report["settings"][name]
        setting = (f"{s['bandwidth_km']} km, bg {s['background']}" if "bandwidth_km" in s
                   else f"bg {s['background']}")
        ws = report["weights"]
        lines.append(f"| {LABELS[name]} | {setting} | {ws['one system'][name]:.2f} | {rc['road'][name]:.2f} | "
                     f"{rc['everyday'][name]:.2f} | {report['recipes']['whole photo']['everyday'][name]:.2f} | "
                     f"{ws['tuned on osv5m only'][name]:.2f} | "
                     f"{ws['tuned on im2gps3k only'][name]:.2f} |")
    lines += ["", "## The switch on the test halves", "",
              "| Switch | Road photos called road-like | Everyday photos called everyday | Mean g, road | Mean g, everyday |",
              "|---|---|---|---|---|"]
    sw = report["switch"]
    for n in sw["osv5m"]:
        lines.append(f"| {n} | {100 * sw['osv5m'][n]['right_side']:.1f}% | {100 * sw['im2gps3k'][n]['right_side']:.1f}% | "
                     f"{sw['osv5m'][n]['mean_g']:.2f} | {sw['im2gps3k'][n]['mean_g']:.2f} |")
    for d, title in [("osv5m", "Road photos (OSV-5M)"), ("im2gps3k", "Everyday photos (Im2GPS3k)")]:
        res = report["datasets"][d]
        lines += ["", f"## {title}", "",
                  "| Map | x blind | Top-1 cell | Top-10 cells | Right country | 50% region holds truth | "
                  "50% region size | 90% region holds truth | 90% region size | Best-cell miss |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        rows = [(LABELS[n] + " alone", res[n]) for n in IMAGE_SOURCES] + [
            ("Fused, one system", res["fused"]),
            ("Fused with learned switch", res["switch: learned"]),
            ("Fused with zero-shot switch", res["switch: zero-shot"]),
            ("Fused with hard switch (all-or-nothing)", res["switch: hard"]),
            ("Fused, tuned on this set only (ceiling)", res["fused, tuned on this set"]),
            (f"**Published: {chosen} switch, everyday photos read whole**", res["published"])]
        for label, m in rows:
            lines.append(f"| {label} | {m['times_blind']:,.0f} | {100 * m['top1']:.1f}% | {100 * m['top10']:.1f}% | "
                         f"{100 * m['country_accuracy']:.1f}% | {100 * m['cover50']:.0f}% | {m['area50_km2']:,.0f} km² | "
                         f"{100 * m['cover90']:.0f}% | {m['area90_km2']:,.0f} km² | "
                         f"{m['best_cell_median_miss_km']:,.0f} km |")
        used, middle = res["published"], res[f"switch: {chosen}"]
        lines += ["", "Without each source (switched system on middle squares, recipes refitted): x blind "
                  + ", ".join(f"without {LABELS[n]} {v['times_blind']:,.0f}" for n, v in res["without each source"].items())
                  + f" (all sources: {middle['times_blind']:,.0f}).", "",
                  "When the published map is confident about the country:", "",
                  "| Top country probability at least | Share of photos | Right country |", "|---|---|---|"]
        for c in used["country_by_confidence"]:
            acc = "n/a" if c["accuracy"] is None else f"{100 * c['accuracy']:.1f}%"
            lines.append(f"| {c['min_conf']:.0%} | {100 * c['share_of_photos']:.1f}% | {acc} |")
    lines += ["", "## Text clues (Phase 3d)", "",
              "How often each clue fires (on all photos of each set, count in brackets) and, when it fires, how "
              "often it fits the truth: for writing system, language and web/phone, the true country is one "
              "where that text is common (at least 30% of people, from CLDR); for place names, the most populous "
              "matched town is in the true country.", "",
              "| Clue | Road photos: fires | Road: fits truth | Everyday photos: fires | Everyday: fits truth |",
              "|---|---|---|---|---|"]
    for name in TEXT_SOURCES:
        a, b = report["datasets"]["osv5m"]["text_clues"][name], report["datasets"]["im2gps3k"]["text_clues"][name]
        def acc(x):
            return "n/a" if x["fits_truth"] is None else f"{100 * x['fits_truth']:.0f}%"
        lines.append(f"| {LABELS[name]} | {100 * a['fires']:.1f}% ({a['n']}) | {acc(a)} | "
                     f"{100 * b['fires']:.1f}% ({b['n']}) | {acc(b)} |")
    for d, title in [("osv5m", "Road photos"), ("im2gps3k", "Everyday photos")]:
        tf = report["datasets"][d].get("text_fired_subset")
        if tf:
            lines.append(f"\n{title} where any text clue fired ({100 * tf['share_of_photos']:.0f}% of the test half): "
                         f"x blind {tf['times_blind_with_text']:,.0f} with text clues, "
                         f"{tf['times_blind_without_text']:,.0f} without.")
    (OUT / "fusion_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(lines))

    ex = ["# Explained answers: a few road photos (OSV-5M test half)", "",
          "Push = weight x log(how many times more likely than a blind guess the source rates the fused answer's "
          "hexagon). Positive pushes argued for the answer, negative against. Photos: "
          "https://www.mapillary.com/app/?pKey=<id> (CC-BY-SA).", ""]
    for e in examples:
        verdict = "right" if e["country"] == e["true_country"] else "wrong"
        ex += [f"## Photo {e['id']}", "",
               f"Answer: {country_name(e['country'])} ({e['conf']:.0%} sure); truth {country_name(e['true_country'])} "
               f"({verdict}); best hexagon {e['miss_km']:,.0f} km from the truth. "
               f"Looks {e['road_like']:.0%} like a road photo. Text clues: {e['text'] or 'none'}.", "",
               "| Source | Weight | Push | Its own top country |", "|---|---|---|---|"]
        for s in sorted(e["sources"], key=lambda s: -abs(s["push"])):
            ex.append(f"| {LABELS[s['source']]} | {s['weight']:.2f} | {s['push']:+.1f} | "
                      f"{country_name(s['own_top_country'])} ({s['own_conf']:.0%}) |")
        ex.append("")
    (OUT / "fusion_examples.md").write_text("\n".join(ex), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
