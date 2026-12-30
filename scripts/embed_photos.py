"""Turn photos into features with a frozen encoder, once, and keep them on disk.

Writes ASTROLABE_BIG/features/<encoder>/<set>/<part>.npz: ids and float16 features (photos, 3, width);
see everyday.Encoder for the three. Finished parts are skipped, so it can be stopped at any time.
It ends by itself after --minutes, to give the card to others, with exit code 3 if photos are left.

Usage: python scripts/gpu.py -- python scripts/embed_photos.py --encoder siglip2 --set road
       --set road320  the 320 px road photos (docs/plan_road.md)
       --set tune   the tune halves of the two test sets (astrolabe.worth), faces blurred, no other test photo
"""

import argparse
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from astrolabe.everyday import FEATURES, Encoder, load_everyday, load_road, open_photo, squash
from astrolabe.road import load_small

PART = 4096


class Files(Dataset):
    def __init__(self, files: list[str], size: int):
        self.files, self.size = files, size

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int):
        with open_photo(self.files[i]) as im:
            return torch.from_numpy(squash(im, self.size).copy())


class TunePhotos(Dataset):
    """Tune photos of a test set, through the class that blurs faces."""

    def __init__(self, name: str, size: int):
        from astrolabe.datasets import Photos, get
        from astrolabe.worth import load

        d = load(name)
        self.ids, self.paths, self.photos, self.size = d["ids"], d["path"], Photos(get(name)), size

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        return torch.from_numpy(squash(self.photos.open(self.ids[i], self.paths[i]), self.size).copy())


def shard_of(file: pd.Series) -> pd.Series:
    """'train512/00/1.jpg' is in train512-00, 'yfcc/shards/003.tar:512:900' in 003."""
    return file.str.extract(r"^(?:.*shards/)?(.*?)(?:\.tar:.*|/[^/]*)$", expand=False).str.replace("/", "-")


def write(enc: Encoder, data: Dataset, ids: list[str], file, args) -> None:
    loader = DataLoader(data, batch_size=args.batch, num_workers=args.workers, pin_memory=True)
    x = torch.cat([enc(b).cpu() for b in loader]).numpy()
    if not np.isfinite(x).all() or np.abs(x).max() > 6e4:
        raise SystemExit(f"{file}: features out of range")
    file.parent.mkdir(parents=True, exist_ok=True)
    np.savez(file.with_suffix(".tmp.npz"), ids=np.array(ids, dtype=str), x=x.astype(np.float16))
    os.replace(file.with_suffix(".tmp.npz"), file)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--set", required=True, choices=["road", "road320", "everyday", "tune"])
    ap.add_argument("--shards", type=int, help="road320: only the first so many shards")
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--minutes", type=float, default=35)
    ap.add_argument("--limit", type=int, help="a speed test on this many photos; nothing is saved")
    args = ap.parse_args()
    torch.set_float32_matmul_precision("high")
    enc, t = Encoder(args.encoder), time.time()
    out = FEATURES / args.encoder / args.set
    if args.set == "tune":
        for name in ("im2gps3k", "osv5m"):
            if not (out / f"{name}.npz").exists():
                d = TunePhotos(name, enc.size)
                write(enc, d, d.ids, out / f"{name}.npz", args)
        return 0
    df: pd.DataFrame = {"road": load_road, "road320": load_small, "everyday": load_everyday}[args.set]()
    if args.shards:
        df = df[df["shard"].astype(int) < args.shards]
    if args.limit:
        d = Files(df["file"].tolist()[:args.limit], enc.size)
        n = 0
        for b in DataLoader(d, batch_size=args.batch, num_workers=args.workers, pin_memory=True):
            y = enc(b)
            n += len(y)
            if n == args.batch:
                torch.cuda.synchronize()
                t = time.time()
        torch.cuda.synchronize()
        print(f"{(n - args.batch) / (time.time() - t):.1f} photos/s, {torch.cuda.max_memory_allocated() / 2**30:.1f} GB, "
              f"features {tuple(y.shape)}, size {y.norm(dim=2).mean(0).tolist()}")
        return 0
    # Parts go by shard, so photos added later don't move the ones already done.
    for shard, g in df.groupby(shard_of(df["file"]), sort=True):
        for k in range(0, len(g), PART):
            file, p = out / f"{shard}_{k // PART:03d}.npz", g.iloc[k:k + PART]
            if file.exists():
                continue
            if time.time() - t > 60 * args.minutes:
                print("time is up; run again for the rest", flush=True)
                return 3
            s = time.time()
            write(enc, Files(p["file"].tolist(), enc.size), p["id"].tolist(), file, args)
            print(f"{file.name}: {len(p)} photos, {len(p) / (time.time() - s):.1f}/s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
