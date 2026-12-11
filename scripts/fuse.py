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

All maps use the land background (results/map_settings*_land.json).
Country accuracy here uses real borders for the truth on both test sets
(OSV-5M's own labels follow the nearest named place; see borders.py).

Writes results/fusion_comparison.md, fusion_metrics.json, fusion_model.json (everything
needed at run time; see fusion.FusionModel) and fusion_examples.md (explanations for a few OSV-5M road photos; no
per-photo Im2GPS3k output is written, as those photos are not ours to show).

Usage: uv run python scripts/fuse.py [--workers 4]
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
from score_maps import BACKGROUNDS, is_tune  # noqa: E402

from astrolabe.borders import Borders  # noqa: E402
from astrolabe.fusion import (CountryTable, Gate, Pool, Stack, blend, country_map, explain, fuse,  # noqa: E402
                              gated, likelihood_map, stack)  # noqa: E402
from astrolabe.geo import haversine_km  # noqa: E402
from astrolabe.hexmap import Base, cell_area_km2, from_points, num_cells  # noqa: E402

CAND = ROOT / "data" / "candidates"
CACHE = ROOT / "data" / "cache"
RESULTS = ROOT / "results"
RES = 3
MAP_SOURCES = ["plonk", "plonk_yfcc", "osv5m_baseline", "geoclip"]
IMAGE_SOURCES = MAP_SOURCES + ["streetclip"]
# Text clues (Phase 3d, from data/ocr/<dataset>.jsonl via astrolabe.textclues). A clue that
# doesn't fire on a photo is a flat map there (no effect).
TEXT_SOURCES = ["script", "language", "web_phone", "place"]
SOURCES = IMAGE_SOURCES + TEXT_SOURCES
LABELS = {"plonk": "PLONK (road)", "plonk_yfcc": "PLONK (Flickr)", "osv5m_baseline": "OSV-5M baseline",
          "geoclip": "GeoCLIP", "streetclip": "StreetCLIP countries", "script": "Text: writing system",
          "language": "Text: language", "web_phone": "Text: web endings and phone codes",
          "place": "Text: place names", "all text clues": "all text clues"}
PLACE_BANDWIDTH_KM = 50
OCR = ROOT / "data" / "ocr"
LANG_MIN_CONF = 0.6
DATASETS = ["osv5m", "im2gps3k"]
# Prompts for the zero-shot version of the road-photo switch (averaged per side).
ROAD_PROMPTS = ["a photo taken from a car on a road", "a Street View photo", "a dashcam photo of a road"]
EVERYDAY_PROMPTS = ["a holiday photo someone took", "a photo of a famous landmark", "a photo of people",
                    "a photo taken indoors", "a photo of nature"]
CLUE_MASS = 0.999  # a country clue keeps its most likely countries up to this much probability
CLUE_MAX = 40


# ---------- per-photo work (runs in worker processes) ----------

_G: dict = {}


def _init(base, country_cells, settings, table=None):
    _G.update(base=base, cc=country_cells, settings=settings, table=table)


def _text_map(name: str, payload, background: float):
    """A text clue's map, or None when it didn't fire."""
    if payload is None:
        return None
    base = _G["base"]
    if name == "place":
        lats, lons, pops = np.array(payload["points"]).T
        return from_points(lats, lons, np.maximum(pops, 1.0), res=RES, bandwidth_km=PLACE_BANDWIDTH_KM,
                           background=background, base=base)
    return likelihood_map(payload["lik"], _G["cc"], background=background, base=base)


def _maps(job) -> list:
    """Every source's map for one photo, with the chosen settings (None for a text clue that didn't fire)."""
    cands, (clue, text) = job[0], job[1]
    base, st = _G["base"], _G["settings"]
    maps = []
    for name in MAP_SOURCES:
        lats, lons, w = cands[name]
        s = st[name]
        maps.append(from_points(lats, lons, w, res=RES, bandwidth_km=s["bandwidth_km"],
                                background=s["background"], base=base))
    maps.append(country_map(clue, _G["cc"], background=st["streetclip"]["background"], base=base))
    for name in TEXT_SOURCES:
        maps.append(_text_map(name, (text or {}).get(name), st.get(name, {}).get("background", 0.1)))
    return maps


def build_stack(job):
    """Only what weight tuning needs: log probabilities (float32), row counts, the true row."""
    tlat, tlon = job[2], job[3]
    st = stack(_maps(job))
    return st.logp.astype(np.float32), st.counts, st.row_of(h3.latlng_to_cell(tlat, tlon, RES))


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
    m = country_map(clue, _G["cc"], background=0.0, base=base) if name == "streetclip" else _text_map(name, clue, 0.0)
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


def load_text_clues(ds_name: str, ids: list[str], borders) -> list[dict | None]:
    """Text clues per photo (same order as ids), or all None if the OCR file is missing."""
    f = OCR / f"{ds_name}.jsonl"
    if not f.exists():
        print(f"{ds_name}: no OCR file ({f.relative_to(ROOT)}); text clues off")
        return [None] * len(ids)
    from lingua import LanguageDetectorBuilder

    from astrolabe.textclues import clues_for_photo
    det = LanguageDetectorBuilder.from_all_languages().with_preloaded_language_models().build()

    def detect(text):
        vals = det.compute_language_confidence_values(text)
        if not vals or vals[0].value < LANG_MIN_CONF:
            return None
        return vals[0].language.iso_code_639_1.name.lower(), float(vals[0].value)

    boxes = {}
    for line in f.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            boxes[r["id"]] = r["boxes"]
    missing = sum(i not in boxes for i in ids)
    if missing:
        print(f"{ds_name}: {missing} photos have no OCR yet; their text clues are off")
    out = []
    for i in ids:
        c = clues_for_photo(boxes.get(i, []), detect_language=detect)
        if c.get("place"):
            # country of the most populous matched town, for the fire/accuracy report
            lat, lon, _ = max(c["place"]["points"], key=lambda p: p[2])
            c["place"]["top_country"] = str(borders.country_of(lat, lon)[0])
        out.append(c)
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


def describe_text(x) -> str:
    """A short description of the text clues that fired (for road-photo examples only)."""
    if not x:
        return ""
    parts = []
    if x.get("script"):
        parts.append(f"writing system {x['script']['code']}")
    if x.get("language"):
        parts.append(f"language {x['language']['code']}")
    if x.get("web_phone"):
        parts.append("web/phone " + ", ".join(x["web_phone"]["codes"]))
    if x.get("place"):
        parts.append("place names " + ", ".join(x["place"]["names"]))
    return "; ".join(parts)


def balanced_acc(g, y) -> float:
    return float(0.5 * (np.mean(g[y == 1] > 0.5) + np.mean(g[y == 0] <= 0.5)))


def _folds(n: int, k: int = 5) -> np.ndarray:
    return np.random.default_rng(0).permutation(n) % k


def out_of_fold(x, y, l2, normalize) -> np.ndarray:
    """Switch outputs for each tune photo from a switch fitted without that photo (5 folds)."""
    f = _folds(len(y))
    g = np.empty(len(y))
    for k in range(5):
        g[f == k] = Gate.fit(x[f != k], y[f != k], l2=l2, normalize=normalize).prob(x[f == k])
    return g


def pick_l2(x, y, normalize) -> float:
    """Penalty with the best balanced 5-fold log loss on the tune photos."""
    def loss(l2):
        g = np.clip(out_of_fold(x, y, l2, normalize), 1e-6, 1 - 1e-6)
        ll = -(y * np.log(g) + (1 - y) * np.log(1 - g))
        return 0.5 * (ll[y == 1].mean() + ll[y == 0].mean())
    return min([1.0, 10.0, 100.0, 1000.0, 10000.0], key=loss)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="photos per test set, for a quick trial")
    args = ap.parse_args()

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
        truth = sample.set_index("id").loc[ids].reset_index()
        truth["border_country"] = borders.country_of(truth.latitude, truth.longitude)
        truth["tune"] = [is_tune(i) for i in ids]

        prior = StreetCLIPPrior(CountryLookup(ROOT / "data" / "osv5m" / "test.csv", exclude_ids=sample["id"]))
        prior.encoder.load_cache(CACHE / f"streetclip_{ds.sample.stem}.npz")
        emb = np.stack([prior.encoder.cache[i][1] for i in ids])
        cp = prior.country_probs(emb)
        missing = sorted(set(prior.codes) - set(country_cells))
        if missing:
            print(f"{ds_name}: StreetCLIP countries with no cells (dropped): {missing}")
        clues = []
        for row in cp:
            order = np.argsort(-row)
            keep = order[: min(CLUE_MAX, int(np.searchsorted(np.cumsum(row[order]), CLUE_MASS)) + 1)]
            clues.append({str(prior.codes[j]): float(row[j]) for j in keep})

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
        data[ds_name] = {"truth": truth, "clues": clues, "cands": cand_lists, "ds": ds, "emb": emb, "zs": zs,
                         "text": text}
        del prior, emb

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

    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(base, country_cells, settings)) as ex:
        for name in ["streetclip"] + TEXT_SOURCES:
            per_d = {}
            for d in DATASETS:
                t = data[d]["truth"]
                pick = [i for i, c in enumerate(payloads(d, name)) if c is not None and t["tune"][i]]
                jobs = [(name, payloads(d, name)[i], t.latitude[i], t.longitude[i]) for i in pick]
                per_d[d] = np.array(list(ex.map(clue_true_prob, jobs, chunksize=50))) if jobs else np.zeros((0, 2))
            n_fired = sum(len(v) for v in per_d.values())

            def clue_score(b):
                return np.mean([np.mean(np.log((1 - b) * v[:, 0] + b * v[:, 1])) for v in per_d.values() if len(v)])

            settings[name] = {"background": max(BACKGROUNDS, key=clue_score) if n_fired else 0.1,
                              "tune_photos_fired": int(n_fired)}
    settings["streetclip"].update(clue_mass=CLUE_MASS, clue_max_countries=CLUE_MAX)
    settings["place"]["bandwidth_km"] = PLACE_BANDWIDTH_KM
    # A source that never fired on a tune photo can't be weighted: it is fixed at 0.
    usable = np.array([settings[n].get("tune_photos_fired", 10**9) >= 10 for n in SOURCES])
    print("settings:", json.dumps(settings))

    # 4. Stacks for every photo.
    stacks = {}
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(base, country_cells, settings)) as ex:
        for d in DATASETS:
            t = data[d]["truth"]
            jobs = list(zip(data[d]["cands"], zip(data[d]["clues"], data[d]["text"]), t.latitude, t.longitude))
            stacks[d] = list(ex.map(build_stack, jobs, chunksize=20))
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

    # 5b. The road-photo switch. Two versions: a classifier on the StreetCLIP embedding, and a
    # zero-shot one from text prompts (2 numbers, so it can't learn camera quirks of the test sets).
    # The recipes are fitted on out-of-fold switch outputs, so they don't over-trust the switch.
    tune_x = {d: data[d]["truth"]["tune"].to_numpy() for d in DATASETS}
    X = {"learned": np.concatenate([data[d]["emb"][tune_x[d]] for d in DATASETS]),
         "zero-shot": np.concatenate([data[d]["zs"][tune_x[d]] for d in DATASETS])[:, None]}
    y = np.concatenate([np.full(tune_x[d].sum(), 1.0 if d == "osv5m" else 0.0) for d in DATASETS])
    gates, g_tune = {}, {}
    for name, x in X.items():
        norm = name == "learned"
        l2 = pick_l2(x, y, norm) if norm else 1e-3
        g_tune[name] = out_of_fold(x, y, l2, norm)
        gates[name] = Gate.fit(x, y, l2=l2, normalize=norm)
        print(f"switch {name}: l2 {l2}, tune out-of-fold balanced accuracy {balanced_acc(g_tune[name], y):.3f}")
    g_tune["constant"] = np.full(len(y), 0.5)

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
        r = gp.fit(mask=np.concatenate([usable, usable]))
        recipes[name] = r.reshape(2, K)
        tune_obj[name] = -gp.objective(r)[0]
        del gp
    one_obj = -tune_both.objective(weights["one system"])[0]
    print(f"tune log score: one system {one_obj:.4f}, constant switch {tune_obj['constant']:.4f} (should match), "
          f"learned {tune_obj['learned']:.4f}, zero-shot {tune_obj['zero-shot']:.4f}")
    # The zero-shot switch is used even though the learned one scores ~1% higher on the tune halves.
    # Checked by eye (2026-12-10): the learned switch recognises the test sets, not the scene. It called a
    # road shot from a car in the everyday set 4% road-like, and road-set photos of a colonnade and a lake
    # road photos. The zero-shot switch (two text prompts, 2 fitted numbers) can't learn camera or
    # compression quirks, and got all of those right. Real uploads won't come from either test set.
    chosen = "zero-shot"
    print("chosen switch:", chosen, "(by design; learned would be", max(["learned", "zero-shot"], key=lambda n: tune_obj[n]), "by tune score)")
    # What each source adds to the switched system: drop it from both recipes and refit.
    gp = gated_pool(g_tune[chosen])
    ablations = {}
    groups = {n: [k] for k, n in enumerate(SOURCES) if usable[k]}
    groups["all text clues"] = [k for k, n in enumerate(SOURCES) if n in TEXT_SOURCES]
    for name, ks in groups.items():
        mask = np.concatenate([usable, usable])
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
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(base, country_cells, settings, table)) as ex:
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
                         ).to_csv(ROOT / "data" / f"switch_scores_{d}.csv", index=False)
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
                    r = per[j][n_img + 2 + variants.index(chosen)]
                    examples.append({"id": t.id[i], "true_country": t.border_country[i], "country": r["country"],
                                     "conf": r["conf"], "miss_km": r["miss"], "sources": per[j][-1],
                                     "road_like": float(g_test[chosen][j]),
                                     "text": describe_text(data[d]["text"][i])})

    RESULTS.mkdir(exist_ok=True)
    report["switch_choice"] = {"chosen": chosen, "tune_log_score": tune_obj, "one_system_tune_log_score": one_obj}
    report["recipes"] = {n: {"road": dict(zip(SOURCES, map(float, r[0]))), "everyday": dict(zip(SOURCES, map(float, r[1])))}
                         for n, r in recipes.items()}
    (RESULTS / "fusion_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    model = {"res": RES, "base": "land", "sea_share": 0.02, "sources": SOURCES, "settings": settings,
             "switch": chosen, "recipes": {"road": recipes[chosen][0].tolist(), "everyday": recipes[chosen][1].tolist()},
             "gate": gates[chosen].to_json(),
             "gate_input": "StreetCLIP image embedding" if chosen == "learned" else
             {"feature": "mean cosine to road prompts minus mean cosine to everyday prompts",
              "road_prompts": ROAD_PROMPTS, "everyday_prompts": EVERYDAY_PROMPTS}}
    (RESULTS / "fusion_model.json").write_text(json.dumps(model), encoding="utf-8")
    write_report(report, examples)


def write_report(report: dict, examples: list) -> None:
    from astrolabe.countries import country_name

    chosen = report["switch_choice"]["chosen"]
    rc = report["recipes"][chosen]
    lines = ["# Fusion (Phase 3c)", "",
             "All sources' maps combined by a weighted log-pool (see `src/astrolabe/fusion.py`). One set of map "
             "settings for both kinds of photo. The weights either are one fixed set (\"one system\") or are "
             "blended per photo by a road-photo switch: weights = g x road recipe + (1 - g) x everyday recipe, "
             "where g is the switch's probability that the photo looks like a road photo. Everything is chosen on "
             "the tune halves of both test sets (each counting equally); every number below is from the test "
             "halves. Land background. Right country uses real borders for the truth on both sets.", "",
             f"Switch used: **{chosen}** ({'a classifier on the StreetCLIP image embedding' if chosen == 'learned' else 'zero-shot: StreetCLIP similarity to road prompts minus everyday prompts, with 2 fitted numbers'}). "
             "The learned switch scores slightly higher here but, checked by eye, recognises the two test sets "
             "(camera, compression) rather than the scene, so it would misjudge real uploads; see HANDOFF.md. "
             "Tune-half log score: " + ", ".join(
                 f"{n} {v:.3f}" for n, v in report["switch_choice"]["tune_log_score"].items())
             + f", one system {report['switch_choice']['one_system_tune_log_score']:.3f} "
             "(a constant switch must equal the one system).", "",
             "## Weights", "", "| Source | Map setting | One system | Road recipe | Everyday recipe | "
             "Tuned on road photos only | Tuned on everyday photos only |", "|---|---|---|---|---|---|---|"]
    for name in SOURCES:
        s = report["settings"][name]
        setting = (f"{s['bandwidth_km']} km, bg {s['background']}" if "bandwidth_km" in s
                   else f"bg {s['background']}")
        ws = report["weights"]
        lines.append(f"| {LABELS[name]} | {setting} | {ws['one system'][name]:.2f} | {rc['road'][name]:.2f} | "
                     f"{rc['everyday'][name]:.2f} | {ws['tuned on osv5m only'][name]:.2f} | "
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
            ("Fused with learned switch" + (" (**used**)" if chosen == "learned" else ""), res["switch: learned"]),
            ("Fused with zero-shot switch" + (" (**used**)" if chosen == "zero-shot" else ""), res["switch: zero-shot"]),
            ("Fused with hard switch (all-or-nothing)", res["switch: hard"]),
            ("Fused, tuned on this set only (ceiling)", res["fused, tuned on this set"])]
        for label, m in rows:
            lines.append(f"| {label} | {m['times_blind']:,.0f} | {100 * m['top1']:.1f}% | {100 * m['top10']:.1f}% | "
                         f"{100 * m['country_accuracy']:.1f}% | {100 * m['cover50']:.0f}% | {m['area50_km2']:,.0f} km² | "
                         f"{100 * m['cover90']:.0f}% | {m['area90_km2']:,.0f} km² | "
                         f"{m['best_cell_median_miss_km']:,.0f} km |")
        used = res[f"switch: {chosen}"]
        lines += ["", "Without each source (switched system, recipes refitted): x blind "
                  + ", ".join(f"without {LABELS[n]} {v['times_blind']:,.0f}" for n, v in res["without each source"].items())
                  + f" (all sources: {used['times_blind']:,.0f}).", "",
                  "When the switched fused map is confident about the country:", "",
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
    (RESULTS / "fusion_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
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
    (RESULTS / "fusion_examples.md").write_text("\n".join(ex), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
