"""Would the colour of the road lines improve the map at all, even if it were read by eye?

Run before training a road-line reader. If labels made by eye don't help, no reader will.
Only the tune half of the road photos is used; the test half stays unread. The bar is in
docs/plan_road_lines.md and was committed before any of these photos was looked at.

A line-colour clue rates all of a country's cells the same, so its effect on the true place
follows from the country probabilities of the map we already have; nothing is fused again.
How often each group of countries shows yellow or white comes from the 400 earlier labelled
photos, never from these. The clue's weight is fitted on four fifths of the photographers
and scored on the rest, in turn.

Usage, in order:
  uv run python scripts/road_line_worth.py look    photos to label, data/road_line_worth/ (local only)
  uv run python scripts/road_line_worth.py maps    country probabilities per photo (local only, a few minutes)
  uv run python scripts/road_line_worth.py score   results/road_line_worth.json
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import fuse as F
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from scipy.optimize import minimize_scalar

from astrolabe.datasets import ROOT, Photos, get
from astrolabe.halves import photographers, tune_mask
from astrolabe.keep import gain

LOCAL = ROOT / "data" / "road_line_worth"
LABELS = ROOT / "eval" / "road_line_worth.csv"
MAPS = LOCAL / "maps.npz"
N, SEED, FOLDS = 400, 13, 5
BUILD, STOP = 0.04, 0.02


def tune_photos() -> pd.DataFrame:
    s = pd.read_csv(get("osv5m").sample, dtype={"id": str}, keep_default_na=False)
    s = s.assign(latitude=s["latitude"].astype(float), longitude=s["longitude"].astype(float), photographer=photographers(s))
    return s[tune_mask(s)].reset_index(drop=True)


def look() -> None:
    if LABELS.exists():
        raise SystemExit(f"{LABELS} exists; it may hold labels. Move it away first.")
    p = tune_photos().sample(N, random_state=SEED).reset_index(drop=True)
    LOCAL.mkdir(parents=True, exist_ok=True)
    photos, w, h = Photos(get("osv5m")), 384, 262
    for s in range(0, N, 12):
        sheet = Image.new("RGB", (4 * w, 3 * (h + 14)), "white")
        for j, r in enumerate(p.iloc[s:s + 12].itertuples()):
            im = photos.open(r.id, r.path).convert("RGB")
            im = im.crop((0, round(0.3 * im.height), im.width, im.height))
            im.thumbnail((w - 4, h))
            sheet.paste(im, (j % 4 * w, j // 4 * (h + 14) + 14))
            ImageDraw.Draw(sheet).text((j % 4 * w + 4, j // 4 * (h + 14) + 1), f"#{r.Index}", fill="black")
        sheet.save(LOCAL / f"look_{s // 12:02d}.png")
    p[["id"]].assign(centre="", edge="").to_csv(LABELS, index_label="n", lineterminator="\n")


def country_probs(job) -> tuple[float, np.ndarray]:
    """The probability of the true place, and of each country, in one photo's fused map."""
    from astrolabe.fusion import fuse, stack

    m = fuse(stack(F._maps(job)), job[4])
    return m.prob_at(job[2], job[3]), F._G["table"].probs(m)


def maps() -> None:
    from astrolabe.borders import Borders
    from astrolabe.countries import CountryLookup
    from astrolabe.fusion import CountryTable, FusionModel, zero_shot_feature
    from astrolabe.hexmap import Base
    from astrolabe.priors.streetclip_prior import StreetCLIPPrior
    from astrolabe.sources import (
        EVERYDAY_PROMPTS,
        MAP_SOURCES,
        ROAD_PROMPTS,
        add_trained_clues,
        load_text_clues,
        streetclip_clue,
        use_trained,
    )

    ds, t, borders = get("osv5m"), tune_photos(), Borders()
    ids, cells = t["id"].tolist(), borders.cells(F.RES)
    base, table = Base(F.RES, frozenset().union(*cells.values()), sea_share=0.02), CountryTable(cells)
    cands = {}
    for n in MAP_SOURCES:
        with np.load(F.CAND / f"{n}{ds.tag}.npz", allow_pickle=False) as z:
            at = {str(i): k for k, i in enumerate(z["ids"])}
            idx = [at[i] for i in ids]
            cands[n] = tuple(z[k][idx] for k in ("lats", "lons", "weights"))
    everyone = pd.read_csv(ds.sample, dtype={"id": str})["id"]
    prior = StreetCLIPPrior(CountryLookup(ROOT / "data" / "osv5m" / "test.csv", exclude_ids=everyone))
    prior.encoder.load_cache(F.CACHE / f"streetclip_{ds.sample.stem}.npz")
    emb = np.stack([prior.encoder.cache[i][1] for i in ids])
    guesses = [streetclip_clue(row, prior.codes) for row in prior.country_probs(emb)]
    text = prior.encoder.encode_text(ROAD_PROMPTS + EVERYDAY_PROMPTS)
    out = {"ids": np.array(ids), "codes": table.codes.astype(str), "photographer": t["photographer"].to_numpy(dtype=str),
           "country": np.array(borders.country_of(t.latitude, t.longitude), dtype=str)}
    for label, folder, trained in (("now", "", ["drive_side"]), ("without_side", "without_drive_side", [])):
        raw = json.loads((ROOT / "results" / folder / "fusion_model.json").read_text(encoding="utf-8"))
        model = FusionModel(raw)
        use_trained(trained)
        g = model.road_likeness(zero_shot_feature(emb, text[:len(ROAD_PROMPTS)], text[len(ROAD_PROMPTS):]))
        texts = add_trained_clues(load_text_clues(ds.name, ids, borders), ds.name, ids, list(cells))
        jobs = [({n: tuple(x[i] for x in cands[n]) for n in MAP_SOURCES}, (guesses[i], texts[i]), t.latitude[i], t.longitude[i],
                 model.weights_for(g[i])) for i in range(len(t))]
        with ProcessPoolExecutor(4, initializer=F._init, initargs=(base, cells, raw["settings"], table, trained)) as ex:
            rows = list(ex.map(country_probs, jobs, chunksize=10))
        out[f"log_true_{label}"] = np.log([r[0] for r in rows])
        out[f"countries_{label}"] = np.stack([r[1] for r in rows])
    np.savez(MAPS, **out)


def change(P: np.ndarray, L: np.ndarray, true: np.ndarray, w: float) -> np.ndarray:
    """How a clue with likelihood L (photos x countries) and weight w moves the log probability of the true place."""
    f = np.log(L)
    top = f.max(1, keepdims=True)
    x = np.exp(w * (f - top))
    sea = np.clip(1 - P.sum(1), 0, None)
    return np.log(x[np.arange(len(P)), true]) - np.log((P * x).sum(1) + sea * x.min(1))


def crossfit(P, L, true, who) -> tuple[np.ndarray, list[float]]:
    """Each photo scored with the weight fitted without its photographer."""
    fold, out, ws = F._folds(who, FOLDS), np.empty(len(P)), []
    for k in range(FOLDS):
        a, b = fold != k, fold == k
        w = minimize_scalar(lambda v, a=a: -change(P[a], L[a], true[a], v).mean(), bounds=(0, 3), method="bounded").x
        out[b] = change(P[b], L[b], true[b], w)
        ws.append(float(w))
    return out, ws


def groups(codes, column: str) -> np.ndarray:
    """Each country's group in the table: its known colour, 'mixed', the one colour a single source gives, or 'unknown'."""
    t = pd.read_csv(ROOT / "src" / "astrolabe" / "line_colours.csv", keep_default_na=False).set_index("country")
    single = [c for c in t.columns if c.endswith(f"_{column}")]
    out = []
    for c in codes:
        g = t.at[c, column] if c in t.index else "unknown"
        if g == "single":
            said = {t.at[c, s] for s in single} - {""}
            g = f"single_{said.pop()}" if len(said) == 1 else "unknown"
        out.append(g)
    return np.array(out)


def rates(column: str) -> dict[str, float]:
    """Per group, how often a photo with one clear colour shows yellow: the 400 earlier labels, pulled towards the overall share."""
    d = pd.concat([pd.read_csv(ROOT / "eval" / f"road_line_{k}.csv", keep_default_na=False) for k in ("trial", "confirm")])
    d = d[d[column].isin(["y", "w"])]
    yellow, g = d[column] == "y", groups(d["country"], column)
    share = yellow.mean()
    names = sorted({*g, "unknown"})
    return {k: float((yellow[g == k].sum() + 2 * share) / ((g == k).sum() + 2)) for k in names} | {"": float(share)}


def likelihood(labels: pd.Series, codes, column: str) -> np.ndarray:
    r = rates(column)
    y = np.array([r.get(k, r[""]) for k in groups(codes, column)])
    L = np.ones((len(labels), len(codes)))
    L[(labels == "y").to_numpy()] = y
    L[(labels == "w").to_numpy()] = 1 - y
    return L


def score() -> None:
    from astrolabe.sources import load_side_clues

    d = pd.read_csv(LABELS, dtype=str, keep_default_na=False)
    if not (d["centre"].isin(list("ywbnu")) & d["edge"].isin(list("ywbnu"))).all():
        raise SystemExit("Some photos have no label yet.")
    with np.load(MAPS) as z:
        m = {k: z[k] for k in z.files}
    codes, at = m["codes"], {c: k for k, c in enumerate(m["codes"])}
    true = np.array([at[c] for c in m["country"]])
    # Does this shortcut work? Driving side is known to help: compare it with the real fusion on the same photos.
    side = np.array([[c["lik"][k] for k in codes] for c in load_side_clues("osv5m", m["ids"].tolist(), codes)])
    quick, w = crossfit(m["countries_without_side"], side, true, m["photographer"])
    test = lambda x, k=slice(None): gain(np.zeros(len(x)), x, m["country"][k], m["photographer"][k])
    out = {"shortcut_on_driving_side": test(quick) | {"weights": w,
           "real_fusion_gain": float((m["log_true_now"] - m["log_true_without_side"]).mean())}}
    pos = {i: k for k, i in enumerate(m["ids"])}
    rows = np.array([pos[i] for i in d["id"]])
    P, tr, who = m["countries_now"][rows], true[rows], m["photographer"][rows]
    centre, edge = likelihood(d["centre"], codes, "centre"), likelihood(d["edge"], codes, "edge")
    out["labels"] = {c: d[c].value_counts().to_dict() for c in ("centre", "edge")}
    out["yellow_rates"] = {"centre": rates("centre"), "edge": rates("edge")}
    for name, L in (("centre", centre), ("centre_and_edge", centre * edge)):
        x, w = crossfit(P, L, tr, who)
        seen = (L != 1).any(1)
        out[name] = test(x, rows) | {"weights": w, "photos_with_a_colour": int(seen.sum()), "gain_on_those": float(x[seen].mean())}
    c = out["centre"]
    out["verdict"] = ("build" if c["gain"] >= BUILD and c["low"] > 0 else "stop" if c["gain"] < STOP else "Alex decides")
    (ROOT / "results" / "road_line_worth.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["look", "maps", "score"])
    {"look": look, "maps": maps, "score": score}[ap.parse_args().step]()
