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
from astrolabe.names import clue_map, commonness, kept, lookup, matches

KM = 25


def readings() -> dict[str, list[tuple[str, str]]]:
    """Photo -> its kept names. Refuses unless every photo has been read."""
    from ask_vlm import answers, saved
    from read_twice import worth_a_second_look
    ids = practice()["id"].tolist()
    first, second = (saved(answers("names", MODEL, w, SIDE)) for w in ("whole", "pieces"))
    if set(ids) - set(first) or {i for i in ids if worth_a_second_look(first[i])} - set(second):
        raise SystemExit("the reading isn't finished")
    return {i: kept(first[i], second[i]) if i in second else [] for i in ids}


def found_for(got) -> pd.DataFrame:
    f = BLURRED / "vlm" / "names" / "found.parquet"
    asked = sorted({n for v in got.values() for _, n in v})
    if f.exists():
        d = pd.read_parquet(f)
        if d.attrs.get("asked") == asked:
            return d
    d = lookup(asked)
    d.attrs["asked"] = asked
    d.to_parquet(f)
    return d


def sheet(got) -> None:
    from PIL import ImageDraw, ImageFont
    out = BLURRED / "vlm" / "names" / "sheet"
    out.mkdir(exist_ok=True)
    rows = [(i, k, n) for i, v in got.items() for k, n in v]
    pick = np.random.default_rng(0).permutation(len(rows))[:60]
    _, show = photos("names")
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


def found(got) -> None:
    d, near = practice().set_index("id"), found_for(got)
    rng = np.random.default_rng(0)
    rows = []
    for i, v in got.items():
        same = d[(d["country"] == d.at[i, "country"]) & (d["person"] != d.at[i, "person"])]
        others = same.iloc[rng.permutation(len(same))[:10]]
        for kind, n in v:
            for longer in (False, True):
                m = matches(n, near, longer)
                rows.append({"id": i, "kind": kind, "longer": longer, "places": len(m),
                             "here": nearest(m, d.at[i, "lat"], d.at[i, "lon"]) <= KM,
                             "there": np.mean([nearest(m, a, b) <= KM for a, b in zip(others["lat"], others["lon"])])
                             if len(others) else np.nan})
    r = pd.DataFrame(rows)
    print(f"{len(got)} photos, {r['id'].nunique()} with a kept name, {len(r) // 2} names")
    print(r.groupby("longer").agg(names=("here", "size"), in_list=("places", lambda x: (x > 0).mean()), here=("here", "mean"),
                                  there=("there", "mean")).round(3).to_string())
    print(r.groupby(["longer", "kind"]).agg(names=("here", "size"), here=("here", "mean"), there=("there", "mean")).round(3).to_string())


def maps_now(ids: list[str]):
    """Our everyday model's own maps. The other models learned from this archive, so today's full map can't be used here."""
    from train_everyday import Maps, scaled

    from astrolabe.everyday import FEATURES, RUNS, checked, to_hexmap
    check = checked()
    m, s = Maps.load(RUNS / check["version"] / "model.pt")
    x, want = {}, set(ids)
    for f in sorted((FEATURES / m.cfg.encoders[0] / "everyday").glob("*.npz")):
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


def choose(got) -> None:
    """Every setting is scored on half a; only the best one is scored on half b."""
    from astrolabe.keep import gain
    from astrolabe.worth import compare
    d, near = practice().set_index("id"), found_for(got)
    half = np.array([zlib.crc32(f"names:{p}".encode()) % 2 for p in d["person"]])
    now = maps_now(d.index.tolist())
    base, named = now[0].base, np.array([bool(got[i]) for i in d.index])

    def clues(longer, few, near_share, spread, pick):
        return [clue_map([commonness(m, few, near_share) for _, n in got[i] if len(m := matches(n, near, longer))], spread, base)
                for i in d.index[pick]]

    def score(s, h):
        pick = np.flatnonzero(half == h)
        e = d.iloc[pick]
        before, after, w = compare([now[k] for k in pick], clues(*s, pick), e["lat"], e["lon"], e["person"].to_numpy())
        g = gain(before, after, e["country"].to_numpy(), e["person"].to_numpy(), 1)
        return g, (after - before)[named[pick]], w

    tried = []
    for s in itertools.product((False, True), (100, 1000, 10000), (0.0, 0.3), (0.1, 0.3, 0.6)):
        g, some, _ = score(s, 0)
        tried.append((g["gain"], s))
        print(s, f"half a {g['gain']:+.4f} | photos with a kept name {some.mean():+.3f}", flush=True)
    best = max(tried)[1]
    g, some, w = score(best, 1)
    out = {"longer": best[0], "few": best[1], "near": best[2], "spread": best[3], "half_a": max(tried)[0],
           "half_b": {k: float(g[k]) for k in ("gain", "low", "high")}, "half_b_named_photos": len(some),
           "half_b_named_gain": float(some.mean()), "weights": w}
    print(json.dumps(out, indent=2))
    (ROOT / "results" / "names_settings.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", required=True, choices=["sheet", "found", "choose"])
    {"sheet": sheet, "found": found, "choose": choose}[ap.parse_args().step](readings())
