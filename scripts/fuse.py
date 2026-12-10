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

Writes results/fusion_comparison.md, fusion_metrics.json, fusion_weights.json
and fusion_examples.md (explanations for a few OSV-5M road photos; no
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
from astrolabe.fusion import CountryTable, Pool, Stack, country_map, explain, fuse, stack  # noqa: E402
from astrolabe.geo import haversine_km  # noqa: E402
from astrolabe.hexmap import Base, cell_area_km2, from_points, num_cells  # noqa: E402

CAND = ROOT / "data" / "candidates"
CACHE = ROOT / "data" / "cache"
RESULTS = ROOT / "results"
RES = 3
MAP_SOURCES = ["plonk", "plonk_yfcc", "osv5m_baseline", "geoclip"]
SOURCES = MAP_SOURCES + ["streetclip"]
LABELS = {"plonk": "PLONK (road)", "plonk_yfcc": "PLONK (Flickr)", "osv5m_baseline": "OSV-5M baseline",
          "geoclip": "GeoCLIP", "streetclip": "StreetCLIP countries"}
DATASETS = ["osv5m", "im2gps3k"]
CLUE_MASS = 0.999  # a country clue keeps its most likely countries up to this much probability
CLUE_MAX = 40


# ---------- per-photo work (runs in worker processes) ----------

_G: dict = {}


def _init(base, country_cells, settings, table=None):
    _G.update(base=base, cc=country_cells, settings=settings, table=table)


def _maps(job) -> list:
    """Every source's map for one photo, with the chosen settings."""
    cands, clue = job[0], job[1]
    base, st = _G["base"], _G["settings"]
    maps = []
    for name in MAP_SOURCES:
        lats, lons, w = cands[name]
        s = st[name]
        maps.append(from_points(lats, lons, w, res=RES, bandwidth_km=s["bandwidth_km"],
                                background=s["background"], base=base))
    maps.append(country_map(clue, _G["cc"], background=st["streetclip"]["background"], base=base))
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
            wk = np.zeros(len(SOURCES))
            wk[k] = 1.0
            sc, sp = table.top(fuse(st, wk))
            per.append({"source": name, "weight": float(w[k]), "push": float(push[k]), "own_top_country": sc,
                        "own_conf": sp})
        out.append(per)
    return out


def clue_true_prob(job):
    """q (the clue's explicit probability on the true cell) and v (its background value there)."""
    clue, tlat, tlon = job
    base = _G["base"]
    m = country_map(clue, _G["cc"], background=0.0, base=base)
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
        data[ds_name] = {"truth": truth, "clues": clues, "cands": cand_lists, "ds": ds}
        del prior, emb

    # StreetCLIP is no longer needed: free it before the worker processes start.
    import gc

    import torch

    from astrolabe.encoders import StreetCLIPEncoder
    StreetCLIPEncoder._shared = None
    gc.collect()
    torch.cuda.empty_cache()

    # 3. StreetCLIP's background: best average tune log score over the two test sets.
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(base, country_cells, settings)) as ex:
        qv = {d: list(ex.map(clue_true_prob, zip(data[d]["clues"], data[d]["truth"].latitude,
                                                 data[d]["truth"].longitude), chunksize=50)) for d in DATASETS}

    def clue_score(b):
        out = []
        for d in DATASETS:
            t = data[d]["truth"]["tune"].to_numpy()
            q, v = np.array(qv[d]).T
            out.append(np.mean(np.log((1 - b) * q[t] + b * v[t])))
        return np.mean(out)

    settings["streetclip"] = {"background": max(BACKGROUNDS, key=clue_score), "clue_mass": CLUE_MASS,
                              "clue_max_countries": CLUE_MAX}
    print("settings:", json.dumps(settings))

    # 4. Stacks for every photo.
    stacks = {}
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(base, country_cells, settings)) as ex:
        for d in DATASETS:
            t = data[d]["truth"]
            jobs = list(zip(data[d]["cands"], data[d]["clues"], t.latitude, t.longitude))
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
    weights = {"one system": tune_both.fit()}
    for d in DATASETS:
        weights[f"tuned on {d} only"] = pool([d], "tune").fit()
    ablations = {}
    for k, name in enumerate(SOURCES):
        mask = np.ones(K, bool)
        mask[k] = False
        ablations[name] = tune_both.fit(mask=mask)
    print({k: np.round(v, 3).tolist() for k, v in weights.items()})

    # 6. Score on the test halves (in workers; only small per-photo numbers come back).
    report = {"settings": settings, "weights": {k: dict(zip(SOURCES, map(float, v))) for k, v in weights.items()},
              "datasets": {}}
    examples = []
    eye = [np.eye(K)[k] for k in range(K)]
    with ProcessPoolExecutor(args.workers, initializer=_init, initargs=(base, country_cells, settings, table)) as ex:
        for d in DATASETS:
            t = data[d]["truth"]
            test_idx = np.flatnonzero(~t["tune"].to_numpy())
            tt = t.iloc[test_idx].reset_index(drop=True)
            wsets = eye + [weights["one system"], weights[f"tuned on {d} only"]]
            # A few explained answers on road photos (OSV-5M images are CC-BY-SA; Im2GPS3k are not ours to show).
            shown = set(np.random.default_rng(3).choice(test_idx, size=min(8, len(test_idx)), replace=False)) \
                if d == "osv5m" else set()
            jobs = [(data[d]["cands"][i], data[d]["clues"][i], t.latitude[i], t.longitude[i], wsets,
                     K + 1 if i in shown else 0) for i in test_idx]
            per = list(ex.map(score_photo, jobs, chunksize=10))
            res = {name: summarize([r[k] for r in per], tt) for k, name in enumerate(SOURCES)}
            res["fused"] = summarize([r[K] for r in per], tt)
            res["fused, tuned on this set"] = summarize([r[K + 1] for r in per], tt)
            test_pool = pool([d], "test")
            drop = {}
            for name, w in ablations.items():
                ls = float(np.mean(test_pool.log_scores(w)))
                drop[name] = {"log_score": ls, "times_blind": float(np.exp(ls + np.log(num_cells(RES))))}
            res["without each source"] = drop
            report["datasets"][d] = res
            print(d, "fused x blind:", round(res["fused"]["times_blind"]))
            for j, i in enumerate(test_idx):
                if i in shown:
                    r = per[j][K]
                    examples.append({"id": t.id[i], "true_country": t.border_country[i], "country": r["country"],
                                     "conf": r["conf"], "miss_km": r["miss"], "sources": per[j][-1]})

    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "fusion_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (RESULTS / "fusion_weights.json").write_text(json.dumps(
        {"res": RES, "base": "land", "sea_share": 0.02, "sources": SOURCES, "settings": settings,
         "weights": report["weights"]["one system"]}, indent=2), encoding="utf-8")
    write_report(report, examples)


def write_report(report: dict, examples: list) -> None:
    from astrolabe.countries import country_name

    lines = ["# Fusion (Phase 3c)", "",
             "All sources' maps combined by a weighted log-pool (see `src/astrolabe/fusion.py`). "
             "One set of map settings and weights for both kinds of photo, chosen on the tune halves of both "
             "test sets (each counting equally); every number below is from the test halves. Land background. "
             "Right country uses real borders for the truth on both sets.", "",
             "## Weights", "", "| Source | Map setting | One system | Tuned on road photos only | "
             "Tuned on everyday photos only |", "|---|---|---|---|---|"]
    for name in SOURCES:
        s = report["settings"][name]
        setting = (f"{s['bandwidth_km']} km, bg {s['background']}" if "bandwidth_km" in s
                   else f"bg {s['background']}")
        ws = report["weights"]
        lines.append(f"| {LABELS[name]} | {setting} | {ws['one system'][name]:.2f} | "
                     f"{ws['tuned on osv5m only'][name]:.2f} | {ws['tuned on im2gps3k only'][name]:.2f} |")
    for d, title in [("osv5m", "Road photos (OSV-5M)"), ("im2gps3k", "Everyday photos (Im2GPS3k)")]:
        res = report["datasets"][d]
        lines += ["", f"## {title}", "",
                  "| Map | x blind | Top-1 cell | Top-10 cells | Right country | 50% region holds truth | "
                  "50% region size | 90% region holds truth | 90% region size | Best-cell miss |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        rows = [(LABELS[n] + " alone", res[n]) for n in SOURCES] + [
            ("**Fused (one system)**", res["fused"]), ("Fused, tuned on this set only", res["fused, tuned on this set"])]
        for label, m in rows:
            lines.append(f"| {label} | {m['times_blind']:,.0f} | {100 * m['top1']:.1f}% | {100 * m['top10']:.1f}% | "
                         f"{100 * m['country_accuracy']:.1f}% | {100 * m['cover50']:.0f}% | {m['area50_km2']:,.0f} km² | "
                         f"{100 * m['cover90']:.0f}% | {m['area90_km2']:,.0f} km² | "
                         f"{m['best_cell_median_miss_km']:,.0f} km |")
        lines += ["", "Without each source (weights refitted): x blind "
                  + ", ".join(f"without {LABELS[n]} {v['times_blind']:,.0f}" for n, v in res["without each source"].items())
                  + f" (all sources: {res['fused']['times_blind']:,.0f}).", "",
                  "When the fused map is confident about the country:", "",
                  "| Top country probability at least | Share of photos | Right country |", "|---|---|---|"]
        for c in res["fused"]["country_by_confidence"]:
            acc = "n/a" if c["accuracy"] is None else f"{100 * c['accuracy']:.1f}%"
            lines.append(f"| {c['min_conf']:.0%} | {100 * c['share_of_photos']:.1f}% | {acc} |")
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
               f"({verdict}); best hexagon {e['miss_km']:,.0f} km from the truth.", "",
               "| Source | Weight | Push | Its own top country |", "|---|---|---|---|"]
        for s in sorted(e["sources"], key=lambda s: -abs(s["push"])):
            ex.append(f"| {LABELS[s['source']]} | {s['weight']:.2f} | {s['push']:+.1f} | "
                      f"{country_name(s['own_top_country'])} ({s['own_conf']:.0%}) |")
        ex.append("")
    (RESULTS / "fusion_examples.md").write_text("\n".join(ex), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
