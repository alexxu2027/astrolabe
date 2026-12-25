"""Open the sealed test sets: once, at the end of a phase, with everything frozen (docs/clue_rule.md).

  --rehearse   score photos of the ordinary test halves instead, with the same code, and check that the
               result equals what scripts/fuse.py saved. Must pass for the frozen model before --open.
  --open       the real thing. Needs Alex's word and ASTROLABE_OPEN_SEALED=1. It refuses unless everything is
               committed and pushed, the lists still match their fingerprints, faces have been found, and the
               rehearsal passed for this exact model. It writes the opening into eval/sealed.json BEFORE any
               model sees a photo, so an opening can't go unrecorded, and refuses a second one. A run that
               stops halfway goes on with the same frozen code.
  --check      only list what still stands in the way. Touches no photo.

Nothing is fitted here: weights, settings and confidence come from results/. For each trained clue in use, the
system without it (results/without_<clue>/) is scored too. A clue whose average gain on the sealed road photos is
zero or less is taken out; one meant for everyday photos only is judged on the sealed everyday photos.
Writes results/sealed.json and results/sealed.md, with no per-photo data.

Usage: uv run python scripts/open_sealed.py --rehearse [--photos 150]
"""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import date

import numpy as np
import pandas as pd

from astrolabe.calibrate import corrected
from astrolabe.datasets import BLURRED, CACHE, CANDIDATES, DATASETS, FACES, ROOT, SEALED, Photos, get
from astrolabe.halves import photographers, tune_mask
from astrolabe.keep import gain
from astrolabe.sealed import fingerprint
from astrolabe.why import confidence_word

RESULTS = ROOT / "results"
LIST = ROOT / "eval" / "sealed.json"
WORK = BLURRED / "sealed"  # local: the rehearsal's verdict and finished steps
CLOSE = 1e-3  # how near the rehearsal's log scores must be to the saved ones


def frozen(folder=RESULTS) -> dict:
    """The files that decide every answer, by fingerprint."""
    model = json.loads((folder / "fusion_model.json").read_text(encoding="utf-8"))
    files = ["fusion_model.json", "confidence.json", *(f"without_{c}/fusion_model.json" for c in clues_in(model))]
    files += [f for f in ("drive_side_folds.json", "poles_check.json") if (folder / f).exists()]
    out = {f: hashlib.sha256((folder / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest() if (folder / f).exists() else "missing"
           for f in files}
    if "everyday" in clues_in(model):
        from astrolabe.everyday import RUNS, checked

        f = RUNS / checked()["version"] / "model.pt"
        out["our everyday model"] = hashlib.sha256(f.read_bytes()).hexdigest() if f.exists() else "missing"
    return out


def clues_in(model: dict) -> list[str]:
    from astrolabe.sources import TRAINED_LOADERS

    return [s for s in model["sources"] if s in TRAINED_LOADERS]


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def in_the_way(log: dict, files: dict, head: str, dirty: str, pushed: bool, rehearsed: dict | None) -> list[str]:
    """Every reason not to open the sets now."""
    why = [f"{f} is missing" for f, h in files.items() if h == "missing"]
    if rehearsed != files:
        why.append("the rehearsal has not passed for this exact model")
    for name, ds in SEALED.items():
        if name not in log or not ds.sample.exists() or fingerprint(ds.sample) != log[name]["sha256"]:
            why.append(f"{name}: the list does not match its fingerprint")
        if not (FACES / f"{name}.csv").exists():
            why.append(f"{name}: faces have not been found yet")
        opened = log.get(name, {}).get("opened", [])
        if opened and not (opened[-1]["commit"] == head and opened[-1]["files"] == files and not opened[-1]["finished"]):
            why.append(f"{name} was already opened on {opened[-1]['date']}")
    started = any(log.get(n, {}).get("opened") for n in SEALED)
    # Once started, the record of the opening itself has changed, and nothing else may have.
    if [x for x in dirty.splitlines() if not (started and x.split()[-1] == "eval/sealed.json")]:
        why.append("some changes are not committed")
    if not pushed:
        why.append("the last commit is not pushed")
    return why


def record(log: dict, files: dict, head: str, finished: bool) -> None:
    for name in SEALED:
        entry = {"date": str(date.today()), "commit": head, "files": files, "finished": finished}
        if log[name]["opened"]:
            log[name]["opened"][-1]["finished"] = finished
        else:
            log[name]["opened"].append(entry)
    tmp = LIST.with_suffix(".tmp")
    tmp.write_text(json.dumps(log, indent=2) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, LIST)


def streetclip_cache(ds) -> None:
    """The StreetCLIP picture codes of every photo (country guesses and the road switch need them)."""
    from astrolabe.encoders import StreetCLIPEncoder

    f = CACHE / f"streetclip_{ds.sample.stem}.npz"
    if f.exists():
        return
    enc, photos = StreetCLIPEncoder.shared(), Photos(ds)
    rows = pd.read_csv(ds.sample, dtype={"id": str})
    for a in range(0, len(rows), 16):
        part = rows.iloc[a:a + 16]
        enc.encode([photos.open(i, p) for i, p in zip(part["id"], part["path"])], list(part["id"]))
    enc.save_cache(f)


def run_models(name: str, clues: list[str]) -> None:
    """Every model's answers for one sealed set, each step once."""
    steps = [["build_candidates.py"], ["run_ocr.py"], *([f"predict_{c}.py"] for c in clues)]
    WORK.mkdir(parents=True, exist_ok=True)
    for cmd in steps:
        mark = WORK / f"{name}-{cmd[0]}.done"
        if not mark.exists():
            subprocess.run([sys.executable, f"scripts/{cmd[0]}", "--dataset", name], cwd=ROOT, check=True)
            mark.write_text("done\n")
    streetclip_cache(SEALED[name])
    subprocess.run([sys.executable, "scripts/view_candidates.py", "--dataset", name], cwd=ROOT, check=True)  # skips finished files


def score(ds, model: dict, others: dict[str, dict], correction: dict, take=None, workers: int = 4) -> pd.DataFrame:
    """One row per photo, from the frozen system and from the systems without one clue. Follows scripts/fuse.py."""
    import fuse as F

    from astrolabe.borders import Borders
    from astrolabe.countries import CountryLookup
    from astrolabe.fusion import CountryTable, FusionModel, zero_shot_feature
    from astrolabe.hexmap import Base
    from astrolabe.priors.streetclip_prior import StreetCLIPPrior
    from astrolabe.sources import EVERYDAY_PROMPTS, MAP_SOURCES, ROAD_PROMPTS, add_trained_clues, load_text_clues, streetclip_clue
    from astrolabe.views import whole_inputs

    fm = FusionModel(model)
    res = model["res"]
    borders = Borders()
    cells = borders.cells(res)
    base = Base(res, frozenset().union(*cells.values()), sea_share=model["sea_share"])
    table = CountryTable(cells)
    sample = pd.read_csv(ds.sample, dtype={"id": str}, keep_default_na=False)
    sample["latitude"], sample["longitude"] = sample["latitude"].astype(float), sample["longitude"].astype(float)
    sample["photographer"] = photographers(sample)
    t = (sample if take is None else sample[take(sample)]).reset_index(drop=True)
    ids = t["id"].tolist()
    t["border_country"] = borders.country_of(t.latitude, t.longitude)
    cands = {}
    for n in MAP_SOURCES:
        with np.load(CANDIDATES / f"{n}{ds.tag}.npz", allow_pickle=False) as z:
            at = {str(i): k for k, i in enumerate(z["ids"])}
            idx = [at[i] for i in ids]
            cands[n] = tuple(z[k][idx] for k in ("lats", "lons", "weights"))
    prior = StreetCLIPPrior(CountryLookup(ROOT / "data" / "osv5m" / "test.csv", exclude_ids=sample["id"]))
    prior.encoder.load_cache(CACHE / f"streetclip_{ds.sample.stem}.npz")
    emb = np.stack([prior.encoder.cache[i][1] for i in ids])
    guesses = [streetclip_clue(row, prior.codes) for row in prior.country_probs(emb)]
    text_emb = prior.encoder.encode_text(ROAD_PROMPTS + EVERYDAY_PROMPTS)
    g = fm.road_likeness(zero_shot_feature(emb, text_emb[:len(ROAD_PROMPTS)], text_emb[len(ROAD_PROMPTS):]))
    whole = whole_inputs(ds.name, [i for i, x in zip(ids, g) if fm.reads_whole(x)], prior)
    guesses = [streetclip_clue(whole[i][1], prior.codes) if i in whole else c for i, c in zip(ids, guesses)]
    places = [whole[x][0] if x in whole else {n: tuple(v[i] for v in cands[n]) for n in MAP_SOURCES} for i, x in enumerate(ids)]
    del prior
    from astrolabe.sources import use_trained

    use_trained(clues_in(model))
    texts = add_trained_clues(load_text_clues(ds.name, ids, borders), ds.name, ids, list(cells))
    out = t[["id", "border_country", "photographer"]].rename(columns={"border_country": "country"}).assign(road_like=g)
    truth = t[["border_country"]]
    for label, m in {"": model, **{f"_without_{c}": o for c, o in others.items()}}.items():
        f = FusionModel(m)
        if (f.whole or {}).get("below") != (fm.whole or {}).get("below"):
            raise ValueError("the two systems read different photos whole; rerun scripts/fuse.py for both")
        jobs = [(places[i], (guesses[i], texts[i]), t.latitude[i], t.longitude[i],
                 [f.weights_for(g[i])], 0) for i in range(len(t))]
        with ProcessPoolExecutor(workers, initializer=F._init, initargs=(base, cells, m["settings"], table, clues_in(m))) as ex:
            rows = [r[0] for r in ex.map(F.score_photo, jobs, chunksize=10)]
        out["log_score" + label] = np.log([r["p"] for r in rows])
        if not label:
            out["miss_km"], out["guess"], out["conf"] = zip(*((r["miss"], r["country"], r["conf"]) for r in rows))
            out["sure"] = corrected(out["conf"], g, correction)
            summary = F.summarize(rows, truth)
    out.attrs["summary"] = summary
    return out


def report(name: str, d: pd.DataFrame, clues: list[str]) -> dict:
    """Everything reported for one set, with ranges that redraw whole countries and whole photographers."""
    zero = np.zeros(len(d))
    share = lambda x, k=slice(None): {q: v for q, v in gain(zero[k], x[k], d["country"][k], d["photographer"][k]).items()
                                      if q in ("gain", "low", "high", "photos")}
    ok = (d["guess"] == d["country"]).to_numpy(float)
    word = np.array([confidence_word(p, True) for p in d["sure"]])
    s = d.attrs["summary"]
    return {"photos": len(d), "right_country": share(ok), "within_200km": share((d["miss_km"] <= 200).to_numpy(float)),
            "median_miss_km": s["best_cell_median_miss_km"], "times_blind": s["times_blind"],
            "holds_truth_50": s["cover50"], "holds_truth_90": s["cover90"],
            "words": {w: share(ok, np.flatnonzero(word == w)) for w in ("confident", "fairly sure", "unsure") if (word == w).any()},
            "clue_gain": {c: gain(d[f"log_score_without_{c}"], d["log_score"], d["country"], d["photographer"]) for c in clues}}


def verdicts(out: dict, clues: list[str]) -> dict[str, bool]:
    """Whether each clue stays: its average gain on the sealed photos it is meant for must be above zero."""
    from astrolabe.sources import EVERYDAY_ONLY

    return {c: out["sealed_everyday" if c in EVERYDAY_ONLY else "sealed_road"]["clue_gain"][c]["gain"] > 0 for c in clues}


def write(out: dict, stays: dict, files: dict, head: str) -> None:
    pc = lambda r: f"{r['gain']:.1%} ({r['low']:.1%} to {r['high']:.1%})"
    lines = ["# Sealed test sets", "",
             f"Opened once, on {date.today()}, with the system frozen at commit `{head[:10]}`. In brackets: the 95% range, redrawing "
             "whole countries and whole photographers.", "",
             "| Set | Photos | Right country | Within 200 km | Typical miss | x blind | 90% region holds the truth |",
             "|---|---|---|---|---|---|---|"]
    for n, r in out.items():
        lines.append(f"| {SEALED[n].label} | {r['photos']:,} | {pc(r['right_country'])} | {pc(r['within_200km'])} | "
                     f"{r['median_miss_km']:,.0f} km | {r['times_blind']:,.0f} | {r['holds_truth_90']:.0%} |")
    lines += ["", "How often it was right by how sure it said it was:", "", "| Set | Word | Photos | Right |", "|---|---|---|---|"]
    lines += [f"| {SEALED[n].label} | {w} | {x['photos']:,} | {pc(x)} |" for n, r in out.items() for w, x in r["words"].items()]
    if stays:
        lines += ["", "What each clue of ours added (log score; it stays if the gain on the photos it is meant for is above zero):", "",
                  "| Clue | " + " | ".join(SEALED[n].label for n in out) + " | Stays |", "|---" * (len(out) + 2) + "|"]
        for c, ok in stays.items():
            cells = [f"{r['clue_gain'][c]['gain']:+.3f} ({r['clue_gain'][c]['low']:+.3f} to {r['clue_gain'][c]['high']:+.3f})"
                     for r in out.values()]
            lines.append(f"| {c} | " + " | ".join(cells) + f" | {'yes' if ok else 'no'} |")
    (RESULTS / "sealed.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    (RESULTS / "sealed.json").write_text(json.dumps({"commit": head, "files": files, "sets": out, "clue_stays": stays}, indent=2) + "\n",
                                         encoding="utf-8", newline="\n")


def rehearse(photos: int, files: dict, model: dict, others: dict, correction: dict) -> None:
    worst = 0.0
    for name, ds in DATASETS.items():
        def take(s):
            test = np.flatnonzero(~tune_mask(s))
            return np.sort(np.random.default_rng(0).choice(test, min(photos, len(test)), replace=False))

        d = score(ds, model, others, correction, lambda s, take=take: s.index.isin(take(s)))
        for label in ("", *(f"_without_{c}" for c in others)):
            old = pd.read_csv(BLURRED / f"fused_scores{label}_{name}.csv", dtype={"id": str}, keep_default_na=False).set_index("id")
            gap = float(np.abs(d["log_score" + label].to_numpy() - old.loc[d["id"], "log_score"].to_numpy(float)).max())
            worst = max(worst, gap)
            print(f"{name}{label}: {len(d)} photos, largest difference in log score {gap:.2g}", flush=True)
        report(name, d, list(others))  # the whole report must work before the real opening
    WORK.mkdir(parents=True, exist_ok=True)
    if worst > CLOSE:
        (WORK / "rehearsed.json").unlink(missing_ok=True)
        raise SystemExit("The rehearsal does NOT match the saved scores. Do not open the sealed sets.")
    (WORK / "rehearsed.json").write_text(json.dumps(files), encoding="utf-8")
    print("Rehearsal passed for the current model.")


def main() -> None:
    ap = argparse.ArgumentParser()
    what = ap.add_mutually_exclusive_group(required=True)
    for w in ("--rehearse", "--check", "--open"):
        what.add_argument(w, action="store_true")
    ap.add_argument("--photos", type=int, default=150, help="rehearsal only: photos per set")
    args = ap.parse_args()
    files = frozen()
    if args.check or args.open:
        log = json.loads(LIST.read_text(encoding="utf-8"))
        head = git("rev-parse", "HEAD")
        pushed = bool(git("branch", "-r", "--contains", head))
        f = WORK / "rehearsed.json"
        why = in_the_way(log, files, head, git("status", "--porcelain"), pushed,
                         json.loads(f.read_text(encoding="utf-8")) if f.exists() else None)
        if args.open and os.environ.get("ASTROLABE_OPEN_SEALED") != "1":
            why.append("ASTROLABE_OPEN_SEALED=1 is not set")
        print("\n".join(f"- {w}" for w in why) or "Nothing stands in the way.")
        if args.check:
            return
        if why:
            raise SystemExit("Not opened.")
    model = json.loads((RESULTS / "fusion_model.json").read_text(encoding="utf-8"))
    clues = clues_in(model)
    others = {c: json.loads((RESULTS / f"without_{c}" / "fusion_model.json").read_text(encoding="utf-8")) for c in clues}
    correction = json.loads((RESULTS / "confidence.json").read_text(encoding="utf-8"))["model"]
    if args.rehearse:
        return rehearse(args.photos, files, model, others, correction)
    record(log, files, head, finished=False)
    out = {}
    for name in SEALED:
        run_models(name, clues)
        out[name] = report(name, score(get(name), model, others, correction), clues)
    write(out, verdicts(out, clues), files, head)
    record(log, files, head, finished=True)
    print((RESULTS / "sealed.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
