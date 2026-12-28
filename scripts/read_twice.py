"""Read the names in a photo twice: once whole, and once more in four enlarged pieces. Local only.

Step A of docs/plan_names.md. The second reading only gets photos where the first found a business, logo, street or
place, and it isn't told what the first one said. Which names count is decided in astrolabe.names, not here.

Sets: `names` and `names2` (2,000 everyday practice photos each, from the `val` split, at most 2 per photographer,
listed once and then fixed), and the tune halves. Small photos are enlarged first, so that the model sees each one at about the same size.
Answers go to data/blurred/vlm/<set>/ and are never committed. Resumable.

Usage: python scripts/gpu.py --ram 10 -- python scripts/read_twice.py --set names
"""

import argparse
import json
import sys
import time

import pandas as pd
from ask_vlm import RUNS, TUNE, answers, codes, end_last_line, saved
from ask_vlm import photos as other_photos
from count_names import items
from PIL import Image
from read_names import ASK

from astrolabe.everyday import open_photo
from astrolabe.trainset import BIG

MODEL, SIDE = "Qwen/Qwen3.5-9B", 1024
SETS = ("names", "names2", "spots", "spots_test")
HALF = {"spots": "practice", "spots_test": "test"}  # docs/plan_spots.md; spots_test is read once, at the end
PIECE = """Copy out the writing you can clearly read in this picture, one item per line, letter by letter as it is written. \
Do not guess, and do not add anything that is not written there. If nothing can be read, answer only: none"""


def practice(name: str = "names") -> pd.DataFrame:
    """`names`: the photos of version 1. `names2`: new ones for version 2, none within 1 km of a version 1 photo by the
    same photographer. The photographers themselves are mostly the same, as `val` has only 1,909."""
    if name in HALF:
        from astrolabe.yfcc import Shards
        return Shards(HALF[name], home=BIG / "spots").rows.assign(id=lambda d: d["id"].astype(str))
    f = RUNS / f"practice_{name}.parquet"
    if not f.exists():
        from astrolabe.geo import haversine_km
        from astrolabe.yfcc import Shards
        d = Shards("val").rows.sort_values("id").sample(frac=1.0, random_state=1)
        d["id"] = d["id"].astype(str)
        if name == "names2":
            old = practice("names")
            m = d.reset_index().merge(old[["person", "lat", "lon"]], on="person", suffixes=("", "_old"))
            close = m[haversine_km(m["lat"], m["lon"], m["lat_old"], m["lon_old"]) < 1]["id"]
            d = d[~d["id"].isin(old["id"]) & ~d["id"].isin(close)]
        d = d[d.groupby("person").cumcount() < 2].head(2000)
        d[["id", "country", "lat", "lon", "person", "year", "shard", "offset", "size"]].reset_index(drop=True).to_parquet(f)
    return pd.read_parquet(f)


def photos(name: str):
    if name not in SETS:
        return other_photos(name)
    d = practice(name)
    home = "spots" if name in HALF else "yfcc"
    at = {i: f"{home}/shards/{s:03d}.tar:{o}:{n}" for i, s, o, n in zip(d["id"], d["shard"], d["offset"], d["size"])}
    return d["id"].tolist(), lambda i: open_photo(at[i]).convert("RGB")


def fill(im: Image.Image, side: int = SIDE) -> Image.Image:
    """Enlarged, at most three times, to about side x side pixels in all. Bigger ones are left to the model's own limit."""
    s = min(3.0, (side * side / (im.width * im.height)) ** 0.5)
    return im if s <= 1 else im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)


def pieces(im: Image.Image, share: float = 0.6) -> list[Image.Image]:
    """Four overlapping corners, each `share` of the width and height."""
    w, h = round(im.width * share), round(im.height * share)
    return [im.crop((x, y, x + w, y + h)) for y in (0, im.height - h) for x in (0, im.width - w)]


def worth_a_second_look(answer: str) -> bool:
    got = items(answer)
    return any(got[k] for k in ("business", "logo", "street", "place"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", nargs="+", default=["names"], choices=[*SETS, *TUNE])
    ap.add_argument("--limit", type=int, default=10**9)
    ap.add_argument("--minutes", type=float, default=240)
    a = ap.parse_args()
    from astrolabe.vlm import Witness
    t0 = time.time()
    w = Witness(MODEL, codes(), max_pixels=SIDE**2, cache_dir=str(BIG / "hf" / "hub"))
    print(f"loaded in {time.time() - t0:.0f} s", flush=True)

    def run(name: str, what: str, ids: list[str], ask) -> bool:
        f = answers(name, MODEL, what, SIDE)
        f.parent.mkdir(parents=True, exist_ok=True)
        end_last_line(f)
        todo, t1 = [i for i in ids if i not in saved(f)], time.time()
        with f.open("a", encoding="utf-8") as out:
            for n, i in enumerate(todo):
                if time.time() - t0 > a.minutes * 60:
                    print(f"{name} {what}: time is up, {len(todo) - n} left", flush=True)
                    return False
                out.write(json.dumps({"id": i, "answer": ask(i)}, ensure_ascii=False) + "\n")
                out.flush()
                if n % 100 == 99:
                    print(f"{name} {what}: {n + 1} of {len(todo)}, {(time.time() - t1) / (n + 1):.1f} s each", flush=True)
        print(f"{name} {what}: done, {len(ids)} photos", flush=True)
        return True

    for name in a.set:
        ids, show = photos(name)
        ids = ids[:a.limit]
        if not run(name, "whole", ids, lambda i, show=show: w.write(fill(show(i)), ASK)):
            return 3
        first = saved(answers(name, MODEL, "whole", SIDE))
        again = [i for i in ids if worth_a_second_look(first[i])]
        if not run(name, "pieces", again, lambda i, show=show: [w.write(fill(p), PIECE) for p in pieces(show(i))]):
            return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
