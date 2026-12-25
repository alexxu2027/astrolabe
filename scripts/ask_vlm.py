"""Ask an open vision-language model where photos were taken, and save its answers. Local only.

Sets: road_a and road_b (road training photos) and everyday_a and everyday_b (the `val` split of docs/data_yfcc.md),
none in a test set, for choosing prompt and settings: b confirms what a chose, and they share no photographer.
And the tune halves of osv5m and im2gps3k.
Other photos can't be asked about. Answers go to data/blurred/vlm/<set>/<model>_<question>_<pixels>.jsonl, one
line per photo. Resumable: photos already there are skipped, and the job stops by itself after --minutes.

Usage: python scripts/gpu.py -- python scripts/ask_vlm.py --set road_a --model Qwen/Qwen3.5-4B --ask plain place
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import zlib

import numpy as np
import pandas as pd

from astrolabe.datasets import BLURRED
from astrolabe.everyday import open_photo
from astrolabe.trainset import BIG
from astrolabe.vlm import MODELS, PLACE, PROMPTS, Witness

OUT, RUNS = BLURRED / "vlm", BIG / "runs" / "vlm"
PRACTICE = ("road_a", "road_b", "everyday_a", "everyday_b")
TUNE = ("osv5m", "im2gps3k")
SIZE, PER_COUNTRY = 400, 4


def everyday(name: str) -> pd.DataFrame:
    """Everyday photos of the `val` split, whole photographers, at most 4 photos each. Listed once, then fixed."""
    f = RUNS / "practice_everyday.parquet"
    if not f.exists():
        from astrolabe.yfcc import Shards
        d = Shards("val").rows.sort_values("id").sample(frac=1.0, random_state=0)
        d = d[d.groupby("person").cumcount() < PER_COUNTRY]
        half = d["person"].map(lambda p: zlib.crc32(p.encode()) % 2)
        d = d.assign(set=np.where(half == 0, *PRACTICE[2:]), latitude=d["lat"], longitude=d["lon"], photographer=d["person"])
        d = d[["id", "country", "latitude", "longitude", "photographer", "year", "shard", "offset", "size", "set"]]
        d = d.assign(id=d["id"].astype(str)).groupby("set").head(SIZE).reset_index(drop=True)
        d.to_parquet(f)
    d = pd.read_parquet(f)
    return d[d["set"] == name].reset_index(drop=True)


def practice(name: str) -> pd.DataFrame:
    """Road training photos: one per photographer, at most 4 per country, none near a road test photo."""
    if name.startswith("everyday"):
        return everyday(name)
    f = RUNS / "practice_road.parquet"
    if not f.exists():
        import duckdb

        from astrolabe.trainset import drop_near_tests
        d = duckdb.sql(f"""
            SELECT p.id, p.path, p.country, l.latitude, l.longitude, l.creator_username AS photographer
            FROM read_parquet('{(BIG / "train512").as_posix()}/*.parquet') p
            JOIN read_parquet('{(BIG / "osv5m_train" / "labels.parquet").as_posix()}') l USING (id)
            WHERE coalesce(l.creator_username, '') <> '' ORDER BY id
        """).df()
        d = drop_near_tests(d).sample(frac=1.0, random_state=0).drop_duplicates("photographer")
        d = d[d.groupby("country").cumcount() < 2 * PER_COUNTRY]
        d["set"] = np.where(d.groupby("country").cumcount() % 2 == 0, *PRACTICE[:2])
        d = d.groupby("set").head(SIZE).reset_index(drop=True)
        d.to_parquet(f)
    d = pd.read_parquet(f)
    return d[d["set"] == name].reset_index(drop=True)


def photos(name: str):
    """The set's ids and a function that opens one of its photos, faces blurred."""
    if name in PRACTICE:  # training photos, saved with their faces already blurred
        d = practice(name)
        if name in PRACTICE[2:]:
            files = [f"yfcc/shards/{s:03d}.tar:{o}:{n}" for s, o, n in zip(d["shard"], d["offset"], d["size"])]
        else:
            files = [f"train512/{p}" for p in d["path"]]
        at = dict(zip(d["id"], files))
        return d["id"].tolist(), lambda i: open_photo(at[i]).convert("RGB")
    from astrolabe.datasets import Photos, get
    from astrolabe.worth import load
    d = load(name)
    at, box = dict(zip(d["ids"], d["path"])), Photos(get(name))
    return list(d["ids"]), lambda i: box.open(i, at[i])


def answers(name: str, model: str, ask: str, side: int):
    return OUT / name / f"{model.split('/')[-1]}_{ask}_{side}.jsonl"


def saved(path) -> dict:
    """Finished lines only: a line cut short by a stop is asked again."""
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                out[r["id"]] = r["answer"]
            except (json.JSONDecodeError, KeyError):
                continue
    return out


def end_last_line(path) -> None:
    """A stop in the middle of a line would otherwise glue the next answer to it, and both would be lost."""
    if path.exists() and path.stat().st_size:
        with path.open("rb+") as f:
            f.seek(-1, 2)
            if f.read(1) != b"\n":
                f.write(b"\n")


def codes() -> list[str]:
    from astrolabe.borders import Borders
    return sorted(Borders().cells(3))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=[*PRACTICE, *TUNE])
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B", choices=list(MODELS))
    ap.add_argument("--ask", nargs="+", default=["plain"], choices=[*PROMPTS, *PLACE])
    ap.add_argument("--side", type=int, default=768, help="photos are shrunk to at most side x side pixels in all")
    ap.add_argument("--draws", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--minutes", type=float, default=35)
    ap.add_argument("--full", action="store_true", help="not in 4 bits")
    a = ap.parse_args()
    import torch

    t0 = time.time()
    ids, show = photos(a.set)
    ids = ids[:a.limit]
    w = Witness(a.model, codes(), four_bit=not a.full, max_pixels=a.side**2, cache_dir=str(BIG / "hf" / "hub"))
    print(f"loaded in {time.time() - t0:.0f} s, {torch.cuda.memory_allocated() / 2**30:.1f} GB on the card", flush=True)
    for ask in a.ask:
        f = answers(a.set, a.model, ask + ("_full" if a.full else ""), a.side)
        f.parent.mkdir(parents=True, exist_ok=True)
        if ask in PROMPTS:
            blank = f.with_suffix(".blank.json")
            if not blank.exists():
                blank.write_text(json.dumps(np.round(w.countries(None, PROMPTS[ask]), 4).tolist()), encoding="utf-8")
        end_last_line(f)
        done, spent, n = saved(f), 0.0, 0
        with f.open("a", encoding="utf-8") as out:
            for i in ids:
                if i in done:
                    continue
                if time.time() - t0 > a.minutes * 60:
                    print(f"{ask}: stopped after {a.minutes:.0f} minutes with {len(done) + n} of {len(ids)} done", flush=True)
                    return 3
                im = show(i)
                t = time.time()
                got = (np.round(w.countries(im, PROMPTS[ask]), 4).tolist() if ask in PROMPTS
                       else w.places(im, PLACE[ask], seed=i, n=a.draws))
                spent, n = spent + time.time() - t, n + 1
                out.write(json.dumps({"id": i, "answer": got}, ensure_ascii=False) + "\n")
                out.flush()
        print(f"{ask}: {len(done) + n} of {len(ids)} done, {spent / max(n, 1):.2f} s a photo, "
              f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
