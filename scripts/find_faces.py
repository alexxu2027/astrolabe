"""Find faces in an evaluation set: data/faces/<dataset>.csv, one row per box.

A photo with no face gets one row with an empty box, so "searched, none found"
and "never searched" stay different.

Usage: uv run python scripts/find_faces.py [--dataset NAME] [--workers 8] [--limit N]
"""

import argparse
from concurrent.futures import ProcessPoolExecutor

import pandas as pd
from PIL import Image
from tqdm import tqdm

from astrolabe.datasets import DATASETS, ROOT, SEALED, get
from astrolabe.faces import find_faces


def one(job):
    key, path = job
    with Image.open(path) as im:
        size, boxes = im.size, find_faces(im)
    return [(key, *size, *b) for b in boxes] or [(key, *size, *[None] * 5)]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="im2gps3k", choices=[*DATASETS, *SEALED])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="only the first N photos, results not saved")
    args = ap.parse_args()
    ds = get(args.dataset, scoring=False)
    sample = pd.read_csv(ds.sample, dtype={"id": str})
    if args.limit:
        sample = sample.head(args.limit)
    jobs = [(r.id, ds.images / r.path) for r in sample.itertuples()]
    find_faces(Image.new("RGB", (64, 64)))  # fetch the weights once, before the workers start
    with ProcessPoolExecutor(args.workers) as ex:
        rows = [r for rs in tqdm(ex.map(one, jobs, chunksize=16), total=len(jobs), mininterval=10) for r in rs]
    out = ROOT / "data" / "faces" / f"{ds.name}.csv"
    df = pd.DataFrame(rows, columns=["id", "width", "height", "x", "y", "w", "h", "score"])
    if not args.limit:
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False, float_format="%.3f")
    print(f"{ds.name}: {df.dropna()['id'].nunique()} of {len(sample)} photos have a detected face ({len(df.dropna())} boxes)")


if __name__ == "__main__":
    main()
