"""Build the training photos from OSV-5M's training half, one shard at a time.

For each shard: download the zip (~2.5 GB), pick a country-balanced share, blur
any faces, shrink to 320 px on the short side, write a Parquet manifest, then
delete the zip. A finished shard is skipped, so the run can be stopped and
restarted. The next shard downloads while the current one is processed, so at
most two zips are on disk.

Faces are searched at 640 px, twice the size that is kept: a face too small to
find there is only a few pixels wide in the saved photo. (Mapillary also blurs
faces before publishing.)

Output, under ASTROLABE_BIG (default M:/astrolabe):
  train320/<shard>/<id>.jpg
  manifest/<shard>.parquet   id, path, place, corrected driving side, creator

Usage: uv run python scripts/build_train_set.py [--shards 20] [--cap 2500] [--workers 8]
"""

import argparse
import io
import os
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import duckdb
import pandas as pd
from PIL import Image

from astrolabe.driving import LEFT
from astrolabe.trainset import BIG, pick

RAW = BIG / "osv5m_train"
SHORT = 320
COLUMNS = ["id", "latitude", "longitude", "country", "region", "sequence", "captured_at", "land_cover",
           "climate", "soil", "dist_sea", "drive_side", "creator_username"]

TYPES = {"latitude": "DOUBLE", "longitude": "DOUBLE", "dist_sea": "DOUBLE"}

_zip = None


def _open(path) -> None:
    global _zip
    _zip = zipfile.ZipFile(path)


def _one(job) -> tuple:
    from astrolabe.faces import blur_boxes, find_faces

    key, member, dest = job
    try:
        im = Image.open(io.BytesIO(_zip.read(member))).convert("RGB")
        boxes = find_faces(im, long_sides=(640,))
        if len(boxes):
            im = blur_boxes(im, boxes)
        s = SHORT / min(im.size)
        if s < 1:
            im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
        im.save(dest, quality=90)
        return key, im.width, im.height, len(boxes)
    except Exception as e:  # one bad photo must not stop the run; it is counted and left out
        return key, 0, 0, repr(e)


def download(shard: str) -> str:
    from huggingface_hub import hf_hub_download

    from astrolabe.pins import DATA

    return hf_hub_download("osv5m/osv5m", f"images/train/{shard}.zip", repo_type="dataset", local_dir=RAW,
                           revision=DATA["osv5m/osv5m"])


def read_labels(ids: list[str]) -> pd.DataFrame:
    """Labels of these photos only. All 4.9 million rows at once take several GB of memory."""
    con = duckdb.connect(config={"threads": 4, "memory_limit": "2GB"})
    slim = RAW / "labels.parquet"
    if not slim.exists():  # made once from train.csv, with the types the manifests have
        text = {"id", "country", "region", "sequence", "creator_username"}
        cols = ", ".join(f"coalesce({c}, '') AS {c}" if c in text else f"CAST(nullif({c}, '') AS {TYPES.get(c, 'BIGINT')}) AS {c}"
                         for c in COLUMNS)
        tmp = slim.with_suffix(".tmp").as_posix()
        con.execute(f"COPY (SELECT {cols} FROM read_csv('{(RAW / 'train.csv').as_posix()}', all_varchar = true)) "
                    f"TO '{tmp}' (FORMAT parquet)")
        os.replace(tmp, slim)
    want = pd.DataFrame({"id": ids})
    con.register("want", want)
    return con.execute(f"SELECT {', '.join(COLUMNS)} FROM read_parquet('{slim.as_posix()}') SEMI JOIN want USING (id)").df()


def build(shard: str, zip_path: str, args) -> None:
    t = time.time()
    with zipfile.ZipFile(zip_path) as z:
        members = {n.rsplit("/", 1)[-1][:-4]: n for n in z.namelist() if n.endswith(".jpg")}
    have = read_labels(list(members))
    keep = pick(have, args.cap, args.shards, seed=args.seed)
    if args.limit:
        keep = keep.sample(args.limit, random_state=0).sort_values("id")
    out = BIG / "train320" / shard
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(i, members[i], str(out / f"{i}.jpg")) for i in keep["id"]]
    with ProcessPoolExecutor(args.workers, initializer=_open, initargs=(zip_path,)) as ex:
        done = pd.DataFrame(list(ex.map(_one, jobs, chunksize=32)), columns=["id", "width", "height", "faces"])
    bad = done[done["width"] == 0]
    if len(bad) > 0.01 * len(done):
        raise RuntimeError(f"shard {shard}: {len(bad)} of {len(done)} photos failed, e.g. {bad['faces'].iloc[0]}")
    done = done[done["width"] > 0].astype({"faces": int})
    m = keep.merge(done, on="id").rename(columns={"drive_side": "osv5m_drive_side"})
    m["drives_left"] = m["country"].isin(LEFT)
    m["shard"] = shard
    m["path"] = shard + "/" + m["id"] + ".jpg"
    dest = BIG / "manifest" / f"{shard}.parquet"
    dest.parent.mkdir(exist_ok=True)
    m.to_parquet(dest.with_suffix(".tmp"), index=False)
    os.replace(dest.with_suffix(".tmp"), dest)  # appears only when the shard is complete
    print(f"shard {shard}: {len(have):,} labelled, kept {len(m):,} from {m['country'].nunique()} countries, "
          f"{(m['faces'] > 0).sum()} with faces, {len(bad)} unreadable, {time.time() - t:.0f} s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=20)
    ap.add_argument("--cap", type=int, default=2500, help="most photos per country over all shards")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="trial run: first shard only, N photos, zip kept, no manifest reuse")
    args = ap.parse_args()

    shards = [f"{i:02d}" for i in range(args.shards)]
    todo = [s for s in shards if not (BIG / "manifest" / f"{s}.parquet").exists()]
    if args.limit:
        build(shards[0], download(shards[0]), args)
        (BIG / "manifest" / f"{shards[0]}.parquet").unlink()
        return
    with ThreadPoolExecutor(1) as pool:
        nxt = pool.submit(download, todo[0]) if todo else None
        for i, s in enumerate(todo):
            path = nxt.result()
            nxt = pool.submit(download, todo[i + 1]) if i + 1 < len(todo) else None
            build(s, path, args)
            os.remove(path)


if __name__ == "__main__":
    main()
