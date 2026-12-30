"""Train the road model's head on frozen features, and score it on road photos by photographers it never saw.

Settings: conf/road.yaml. Every road `val` photo is scored twice: read from the large copy (as a user's photo or a
test photo would be) and from the 320 px copy (as the training photos are). Everything tried is appended to
ASTROLABE_BIG/runs/road/tried.jsonl, with the score of each photo beside it, so that two runs can be compared.

Usage: python scripts/gpu.py --card 5 --ram 8 -- python scripts/train_road.py --train small --shards 16 ["hidden=2048 drop=0.5" ...]
       --train large   the 40,388 photos we have in both sizes, large copies
       --train same    the same photos, small copies
       --train small   all small copies (of the first --shards parts)
       --fold K        leave out one fifth of the photographers
       --save NAME     keep the finished model (one setting only)
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from omegaconf import OmegaConf
from train_everyday import DEV, MOST_PER_PERSON, Bank, Maps, prepare

from astrolabe.datasets import ROOT
from astrolabe.everyday import FEATURES, load_everyday, load_road, side_by_side
from astrolabe.road import fold_of, load_small
from astrolabe.trainset import BIG

RUNS = BIG / "runs" / "road"
READ = {"large": "road", "small": "road320"}  # the two copies of a photo, and where their features are


def features_of(folder: str, ids: pd.Series, layers) -> tuple[torch.Tensor, np.ndarray]:
    """The features of these photos, in this order, and which of them have any."""
    where, parts, at = pd.Index(ids), [], []
    for f in sorted((FEATURES / "pe" / folder).glob("*.npz")):
        if f.name.endswith(".tmp.npz"):
            continue
        with np.load(f) as z:
            i = where.get_indexer(z["ids"])
            if (i >= 0).any():
                parts.append(z["x"][i >= 0][:, list(layers)])
                at.append(i[i >= 0])
    at = np.concatenate(at)
    order = np.argsort(at)
    have = np.zeros(len(ids), bool)
    have[at] = True
    return torch.from_numpy(np.concatenate(parts)[order]), have


class RoadBank(Bank):
    """Everyday and road training photos, and the held-out road photos in both sizes (kinds `large` and `small`)."""

    def __init__(self, train: str, layers, shards: int | None = None, fold: int | None = None, split: str = "val"):
        big = load_road()
        held = big[big["split"] == split]
        # The same photos of a busy photographer as in train_everyday.Bank.
        rank = held.assign(h=pd.util.hash_array(held["id"].to_numpy(dtype=object))).sort_values("h").groupby("who").cumcount()
        held = held[rank.sort_index() < MOST_PER_PERSON]
        road = load_small()
        road = road[road["split"] == "train"]
        if train != "small":
            road = road[road["id"].isin(big["id"])]
        elif shards:
            road = road[road["shard"].astype(int) < shards]
        everyday = load_everyday()
        everyday = everyday[everyday["split"] == "train"]
        frames, xs, self.missing = [], [], 0
        for df, folder, kind in ((everyday, "everyday", "everyday"), (road, READ["large" if train == "large" else "small"], "road"),
                                 (held, READ["large"], "large"), (held, READ["small"], "small")):
            x, have = features_of(folder, df["id"], layers)
            self.missing += int((~have).sum())
            if kind in ("large", "small") and not have.all():
                raise SystemExit(f"{(~have).sum()} held-out photos have no features ({kind})")
            keep = np.ones(len(x), bool)
            df = df[have].assign(kind=kind)
            if fold is not None and kind in ("everyday", "road"):
                keep = (df["who"].map(fold_of) != fold).to_numpy()
            frames.append(df[keep])
            xs.append(x[torch.from_numpy(keep)])
        self.df = pd.concat(frames, ignore_index=True).drop(columns="shard")
        self.found, self.layers, self.x = len(self.df), list(layers), {"pe": torch.cat(xs)}
        assert not set(self.df["who"][self.df["split"] == "train"]) & set(held["who"])

    def features(self, encoders, layers) -> torch.Tensor:
        """As Bank.features, in pieces, so that a large collection fits on the card."""
        pick = [self.layers.index(k) for k in layers]
        x = self.x["pe"]
        out = torch.empty((len(x), len(pick) * x.shape[2]), dtype=torch.float16, device=DEV)
        for i in range(0, len(x), 16384):
            b = x[i:i + 16384].to(DEV)
            out[i:i + 16384] = side_by_side([b[:, k] for k in pick])
        return out


def run(bank: RoadBank, cfg, grid, kernel) -> tuple[dict, Maps, dict]:
    """Settings of the maps are fitted on each kind of held-out photo for itself, as for the everyday model."""
    m, df = Maps(bank, cfg, grid, kernel), bank.df
    out, scores = {"train_photos": len(m.train), "road_photos": int((df["kind"] == "road").sum()), "classes": len(m.centres)}, {}
    j = np.random.default_rng(0).permutation(np.flatnonzero(df["kind"] == "road"))[:5000]
    jt = torch.tensor(j, device=DEV)
    seen = m.answers(m.x[jt], m.who[jt])
    for kind in ("large", "small"):
        i = np.flatnonzero(df["kind"] == kind)
        ans = m.answers(m.x[torch.tensor(i, device=DEV)])
        s = m.tune(ans, m.rows[i])
        out[kind] = {"settings": {a: b for a, b in s.items() if a not in ("alone", "log_score")}, "alone": s["alone"]}
        r = scores[kind] = m.score(ans, out[kind]["settings"], df.iloc[i], m.rows[i])
        q = m.score(seen, out[kind]["settings"], df.iloc[j], m.rows[j])
        out[kind] |= {"log_score": float(r["log_score"].mean()), "right": float(r["right"].mean()), "median_km": float(r["km"].median()),
                      "photos": len(r), "train_right": float(q["right"].mean()),
                      "gap_points": round(100 * float(q["right"].mean() - r["right"].mean()), 1)}
    return out, m, scores


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("changes", nargs="*", default=[""])
    ap.add_argument("--train", required=True, choices=["large", "same", "small"])
    ap.add_argument("--shards", type=int)
    ap.add_argument("--fold", type=int)
    ap.add_argument("--save")
    args = ap.parse_args()
    if args.save and len(args.changes) != 1:
        raise SystemExit("--save takes one setting")
    base = OmegaConf.load(ROOT / "conf" / "road.yaml")
    cfgs = [OmegaConf.merge(base, OmegaConf.from_dotlist(c.split())) for c in args.changes]
    RUNS.mkdir(parents=True, exist_ok=True)
    t = time.time()
    bank = RoadBank(args.train, sorted({k for c in cfgs for k in c.layers}), args.shards, args.fold)
    print(bank.df.groupby(["kind", "split"]).size().to_dict(), f"{bank.missing:,} without features, {time.time() - t:.0f} s", flush=True)
    if bank.missing > 0.001 * bank.found:  # the same limit as train_everyday.py
        raise SystemExit("finish embed_photos.py --set road320 first")
    km = None
    for change, cfg in zip(args.changes, cfgs):
        t = time.time()
        if cfg.kernel_km != km:
            (grid, kernel), km = prepare(cfg.kernel_km), cfg.kernel_km
        out, m, scores = run(bank, cfg, grid, kernel)
        key = f"{time.time_ns() // 10**6}"
        row = {"key": key, "train": args.train, "shards": args.shards, "fold": args.fold, "change": change,
               "cfg": OmegaConf.to_container(cfg), "out": out, "seconds": round(time.time() - t)}
        pd.concat([r.assign(read=k) for k, r in scores.items()]).to_parquet(RUNS / f"val_{key}.parquet", index=False)
        with (RUNS / "tried.jsonl").open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(row, default=float) + "\n")
        print(key, change or "(base)", json.dumps(out, default=float), f"{row['seconds']} s", flush=True)
        if args.save:
            m.save(RUNS / f"{args.save}.pt", out["large"]["settings"])
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
