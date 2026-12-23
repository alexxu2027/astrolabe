"""Find utility poles in the full-size training photos (scripts/fetch_full_size.py).

Uses the detector, wording and certainty that passed the object trial. Writes
one table of boxes per shard to ASTROLABE_BIG/poles/<shard>.parquet; the
cut-outs are made from the photos when a model trains, so they are not saved.
Boxes down to 0.25 are kept, but only those at 0.35 or more passed the trial.

A stopped run picks up at the last 500 photos. It waits for shards that are
still downloading. Half precision, which moved one box in about 30 across the
0.35 line on trial photos.

Usage: uv run python scripts/find_poles.py [--shards 6] [--limit N]
"""

import argparse
import time

import pandas as pd
from object_trial import ASK, CONFIRM, LOWEST
from PIL import Image

from astrolabe.detect import Detector
from astrolabe.trainset import BIG

PHOTOS, OUT = BIG / "train512", BIG / "poles"
COLUMNS = ["id", "score", "x0", "y0", "x1", "y1", "width", "height"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None, help="trial run: first shard only, N photos, nothing saved")
    args = ap.parse_args()
    detector = Detector(list(ASK), half=True)
    OUT.mkdir(exist_ok=True)
    for s in (f"{i:02d}" for i in range(args.shards)):
        done = OUT / f"{s}.parquet"
        if done.exists():
            continue
        while not (PHOTOS / f"{s}.parquet").exists():
            time.sleep(30)
        ids = pd.read_parquet(PHOTOS / f"{s}.parquet")["id"].tolist()[: args.limit]
        t, found = time.time(), 0
        for k in range(0, len(ids), 500):
            part = OUT / f"{s}_{k:06d}.part"
            if part.exists() and not args.limit:
                continue
            rows = []
            for i in ids[k:k + 500]:
                with Image.open(PHOTOS / s / f"{i}.jpg") as im:
                    im = im.convert("RGB")
                rows += [[i, round(sure, 4), *(round(v, 1) for v in box), im.width, im.height]
                         for phrase, sure, *box in detector(im, LOWEST) if ASK[phrase] == "pole"]
            df = pd.DataFrame(rows, columns=COLUMNS)
            found += df[df["score"] >= CONFIRM["certainty"]]["id"].nunique()
            if args.limit:
                break
            df.to_parquet(part.with_suffix(".tmp"), index=False)
            part.with_suffix(".tmp").replace(part)
        print(f"shard {s}: {len(ids):,} photos, {found:,} newly found with a pole, {time.time() - t:.0f} s", flush=True)
        if args.limit:
            return
        parts = sorted(OUT.glob(f"{s}_*.part"))
        pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True).to_parquet(done.with_suffix(".tmp"), index=False)
        done.with_suffix(".tmp").replace(done)
        for p in parts:
            p.unlink()


if __name__ == "__main__":
    main()
