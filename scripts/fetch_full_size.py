"""Fetch some training photos again at full size (512 px high), to cut objects out of them.

build_train_set.py kept only 320 px copies. This takes the same photos from the
first few shards, at most --cap per country, blurs faces and saves them under
ASTROLABE_BIG as train512/<shard>/<id>.jpg. A zip is deleted once its photos are
saved, and a finished shard is skipped, so the run can be stopped and restarted.

Usage: uv run python scripts/fetch_full_size.py [--shards 6] [--cap 360] [--workers 6]
"""

import argparse
import io
import math
import os
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import pandas as pd
from build_train_set import download
from PIL import Image

from astrolabe.trainset import BIG

OUT = BIG / "train512"
_zip = None


def _open(path) -> None:
    global _zip
    _zip = zipfile.ZipFile(path)


def _one(job) -> tuple[str, str]:
    from astrolabe.faces import blur_faces

    key, member, dest = job
    try:
        if not os.path.exists(dest):
            blur_faces(Image.open(io.BytesIO(_zip.read(member))).convert("RGB"))[0].save(dest + ".part", "JPEG", quality=92)
            os.replace(dest + ".part", dest)
        return key, ""
    except Exception as e:  # one bad photo must not stop the run; it is counted and left out
        return key, repr(e)


def wanted(shard: str, shards: int, cap: int) -> pd.DataFrame:
    """An even share of the cap from each shard, drawn from the photos the 320 px set already uses."""
    m = pd.read_parquet(BIG / "manifest" / f"{shard}.parquet", columns=["id", "country", "path"])
    m = m.sample(frac=1, random_state=0)
    return m[m.groupby("country").cumcount() < math.ceil(cap / shards)].sort_values("id")


def build(shard: str, zip_path: str, args) -> None:
    t = time.time()
    keep = wanted(shard, args.shards, args.cap)
    with zipfile.ZipFile(zip_path) as z:
        members = {n.rsplit("/", 1)[-1][:-4]: n for n in z.namelist() if n.endswith(".jpg")}
    (OUT / shard).mkdir(parents=True, exist_ok=True)
    jobs = [(i, members[i], str(OUT / shard / f"{i}.jpg")) for i in keep["id"]]
    with ProcessPoolExecutor(args.workers, initializer=_open, initargs=(zip_path,)) as ex:
        bad = [(i, e) for i, e in ex.map(_one, jobs, chunksize=32) if e]
    if len(bad) > 0.01 * len(jobs):
        raise RuntimeError(f"shard {shard}: {len(bad)} of {len(jobs)} photos failed, e.g. {bad[0]}")
    done = keep[~keep["id"].isin([i for i, _ in bad])]
    done.to_parquet(OUT / f"{shard}.parquet.part", index=False)
    os.replace(OUT / f"{shard}.parquet.part", OUT / f"{shard}.parquet")  # appears only when the shard is complete
    print(f"shard {shard}: {len(done):,} photos, {len(bad)} unreadable, {time.time() - t:.0f} s", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=6)
    ap.add_argument("--cap", type=int, default=360, help="most photos per country over all shards")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    todo = [s for s in (f"{i:02d}" for i in range(args.shards)) if not (OUT / f"{s}.parquet").exists()]
    with ThreadPoolExecutor(1) as pool:
        nxt = pool.submit(download, todo[0]) if todo else None
        for i, s in enumerate(todo):
            path = nxt.result()
            nxt = pool.submit(download, todo[i + 1]) if i + 1 < len(todo) else None
            build(s, path, args)
            os.remove(path)


if __name__ == "__main__":
    main()
