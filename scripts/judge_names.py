"""Steps A to C of docs/plan_names.md, on everyday practice photos only. Local only: it handles names from photos.

--step sheet   60 random kept names as pictures to check by eye (A): the photo and the two readings
--step found   how many kept names are in the list near the true place (B)
--step choose  settings chosen on half the photographers, confirmed on the other half (C)

Usage: python scripts/judge_names.py --step found
"""

import argparse
import itertools
import json
import zlib

import numpy as np
import pandas as pd
import torch
from read_twice import MODEL, SIDE, photos, practice

from astrolabe.datasets import BLURRED, ROOT
from astrolabe.geo import haversine_km
from astrolabe.names import LEAST, clue_map, commonness, kept, look_up_all, places_of, region, sorted_as_place

KM = 25


def readings(name: str) -> dict[str, list[tuple[str, str]]]:
    """Photo -> its kept names that are on a place's own sign or a signpost. Refuses unless every photo has been read."""
    from ask_vlm import answers, saved
    from read_twice import worth_a_second_look
    ids = list(photos(name)[0])
    first, second, sort = (saved(answers(name, MODEL, w, SIDE)) for w in ("whole", "pieces", "sort"))
    if set(ids) - set(first) or {i for i in ids if worth_a_second_look(first[i])} - set(second):
        raise SystemExit("the reading isn't finished")
    got = {i: kept(first[i], second[i]) if i in second else [] for i in ids}
    if {i for i, v in got.items() if v} - set(sort):
        raise SystemExit("the sorting isn't finished")
    return {i: [(k, n) for k, n in v if sorted_as_place(sort[i][n], LEAST)] for i, v in got.items()}


def usable(got) -> tuple[dict, dict]:
    """The names that aren't too common, and each name's places in the list."""
    found = look_up_all(sorted({n for v in got.values() for _, n in v}))
    at = {n: places_of(n, found) for v in got.values() for _, n in v}
    return {i: [(k, n) for k, n in v if at[n] is not None] for i, v in got.items()}, at


def clue(n: str, at: dict, few: float, near: float, states: bool) -> dict[str, float]:
    """What one name says about each hexagon. With `states`, a country's or state's name counts as its whole area."""
    return (region(n) if states else {}) or commonness(at[n], few, near)


def sheet(got, name: str) -> None:
    from PIL import ImageDraw, ImageFont
    out = BLURRED / "vlm" / name / "sheet"
    out.mkdir(exist_ok=True)
    rows = [(i, k, n) for i, v in got.items() for k, n in v]
    pick = np.random.default_rng(0).permutation(len(rows))[:60]
    _, show = photos(name)
    font = ImageFont.truetype("msgothic.ttc", 26)
    print(f"{len(rows)} kept names on {len({r[0] for r in rows})} photos")
    from PIL import Image
    for page in range(0, len(pick), 6):
        s = Image.new("RGB", (1560, 1160), "white")
        for j, r in enumerate(pick[page:page + 6]):
            i, k, n = rows[r]
            im = show(i)
            im.thumbnail((510, 510))
            x, y = 520 * (j % 3), 580 * (j // 3)
            s.paste(im, (x, y))
            ImageDraw.Draw(s).text((x + 4, y + 520), f"{page + j + 1}. {k}: {n}"[:38], "black", font=font)
        s.save(out / f"{page // 6}.png")
    print(out)


def nearest(places: pd.DataFrame, lat: float, lon: float) -> float:
    return float(haversine_km(lat, lon, places["lat"].to_numpy(), places["lon"].to_numpy()).min()) if len(places) else np.inf


def found(got, name: str) -> None:
    d = practice(name).set_index("id")
    sure = sum(map(len, got.values()))
    got, at = usable(got)
    rng, rows = np.random.default_rng(0), []
    for i, v in got.items():
        same = d[(d["country"] == d.at[i, "country"]) & (d["person"] != d.at[i, "person"])]
        others = same.iloc[rng.permutation(len(same))[:20]]
        for kind, n in v:
            m = at[n]
            km = nearest(m, d.at[i, "lat"], d.at[i, "lon"])
            rows.append({"id": i, "kind": kind, "places": len(m), "km": km, "here": km <= KM,
                         "there": np.mean([nearest(m, a, b) <= KM for a, b in zip(others["lat"], others["lon"])])
                         if len(others) else np.nan})
    r = pd.DataFrame(rows)
    here, there = r["here"].mean(), r["there"].mean()
    print(f"{len(got)} photos | {sure} names on a place's sign, {len(r)} not too common, on {r['id'].nunique()} photos")
    print(f"in the list {(r['places'] > 0).mean():.1%} | near the true place {here:.1%} (mark 30%) | near another photo's "
          f"{there:.1%} | {here / there:.2f} times (mark 3) | {'PASSES' if here >= 0.3 and here >= 3 * there else 'MISSES'}")
    by = r.groupby("id")["here"].any()
    who = d.loc[by.index, "person"].to_numpy()
    draws = [r.set_index("id").loc[np.concatenate([by.index[who == p] for p in g])] for g in
             (rng.choice(np.unique(who), len(np.unique(who))) for _ in range(300))]
    print("95% ranges, photographers redrawn: near", np.quantile([x["here"].mean() for x in draws], [0.025, 0.975]).round(3),
          "times", np.quantile([x["here"].mean() / x["there"].mean() for x in draws], [0.025, 0.975]).round(1))
    print(f"photos with a name near the true place: {by.sum()}; within 1 km: {(r[r['km'] <= 1]['id']).nunique()}")


def maps_now(ids: list[str]):
    """Our everyday model's own maps. The other models learned from this archive, so today's full map can't be used here."""
    from train_everyday import Maps, scaled

    from astrolabe.everyday import FEATURES, RUNS, checked, to_hexmap
    check = checked()
    m, s = Maps.load(RUNS / check["version"] / "model.pt")
    x, want = {}, set(ids)
    for f in sorted(f for d in ("everyday", "spots") for f in (FEATURES / m.cfg.encoders[0] / d).glob("*.npz")):
        with np.load(f) as z:
            hit = [k for k, i in enumerate(z["ids"].tolist()) if i in want]
            if hit:
                x |= dict(zip(z["ids"][hit].tolist(), z["x"][hit]))
    x = torch.from_numpy(np.stack([x[i] for i in ids]))
    out = []
    with torch.no_grad():
        ans = m.answers(scaled([x[:, k] for k in m.cfg.layers]))
        for k in range(0, len(x), 128):
            for row in m.full(ans, {**s, "background": 0.0}, slice(k, k + 128)).cpu().numpy():
                out.append(to_hexmap(row, s["background"], m.grid))
    return out


def choose(got, name: str) -> None:
    """Every setting is scored on half a; only the best one is scored on half b."""
    from astrolabe.keep import gain
    from astrolabe.worth import compare
    d = practice(name).set_index("id")
    got, at = usable(got)
    half = np.array([zlib.crc32(f"names:{p}".encode()) % 2 for p in d["person"]])
    now = maps_now(d.index.tolist())
    base, named = now[0].base, np.array([bool(got[i]) for i in d.index])

    def clues(few, near_share, states, spread, pick):
        return [clue_map([clue(n, at, few, near_share, states) for _, n in got[i]], spread, base) for i in d.index[pick]]

    def score(s, h):
        pick = np.flatnonzero(half == h)
        e = d.iloc[pick]
        before, after, w = compare([now[k] for k in pick], clues(*s, pick), e["lat"], e["lon"], e["person"].to_numpy())
        g = gain(before, after, e["country"].to_numpy(), e["person"].to_numpy(), 1)
        return g, (after - before)[named[pick]], w

    tried = []
    for s in itertools.product((100, 1000, 10000), (0.0, 0.3), (False, True), (0.1, 0.3, 0.6)):
        g, some, _ = score(s, 0)
        tried.append((g["gain"], s))
        print(s, f"half a {g['gain']:+.4f} | photos with a kept name {some.mean():+.3f}", flush=True)
    best = max(tried)[1]
    g, some, w = score(best, 1)
    out = {"few": best[0], "near": best[1], "states": best[2], "spread": best[3], "least": LEAST, "half_a": max(tried)[0],
           "half_b": {k: float(g[k]) for k in ("gain", "low", "high")},
           "half_b_named_photos": len(some),
           "half_b_named_gain": float(some.mean()), "weights": w}
    print(json.dumps(out, indent=2))
    (ROOT / "results" / "names_settings.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True, choices=["sheet", "found", "choose"])
    ap.add_argument("--set", default="names2", choices=["names", "names2"])
    a = ap.parse_args()
    {"sheet": sheet, "found": found, "choose": choose}[a.step](readings(a.set), a.set)
