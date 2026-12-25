"""Try settings for the everyday model on val, each a change to conf/everyday.yaml, and list them best first.

Every setting tried is appended to ASTROLABE_BIG/runs/everyday/sweep.jsonl, so nothing tried is forgotten.
Stops by itself after --minutes; settings already in the file for the same photos are skipped.

Usage: python scripts/gpu.py --card 5 -- python scripts/sweep_everyday.py "hidden=0" "hidden=2048 drop=0.5" ...
"""

import argparse
import json
import time

from omegaconf import OmegaConf
from train_everyday import Bank, prepare, run

from astrolabe.datasets import ROOT
from astrolabe.everyday import RUNS


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("changes", nargs="*", help='each one a set of changes, such as "hidden=0 drop=0.2"; "" for none')
    ap.add_argument("--kinds", nargs="+", default=["road", "everyday"])
    ap.add_argument("--minutes", type=float, default=35)
    ap.add_argument("--base", default="", help="changes made to every setting")
    args = ap.parse_args()
    base = OmegaConf.load(ROOT / "conf" / "everyday.yaml")
    make = lambda c: OmegaConf.merge(base, OmegaConf.from_dotlist(args.base.split() + c.split()))
    cfgs = [make(c) for c in args.changes]
    encoders = sorted({e for c in cfgs for e in c.encoders})
    layers = sorted({k for c in cfgs for k in c.layers})
    t, bank = time.time(), Bank(encoders, layers, args.kinds)
    photos = bank.df.groupby(["kind", "split"]).size()
    print(photos.to_string(), flush=True)
    if bank.missing:
        print(f"NOTE: {bank.missing:,} photos have no features yet, so this is a partial search", flush=True)
    log, rows = RUNS / "sweep.jsonl", []
    log.parent.mkdir(parents=True, exist_ok=True)
    done = {json.dumps([r["cfg"], r["photos"]]): r for r in map(json.loads, log.open(encoding="utf-8"))} if log.exists() else {}
    grid, kernel, km = None, None, None
    for change, cfg in zip(args.changes, cfgs):
        plain = {k: v for k, v in OmegaConf.to_container(cfg).items() if k not in ("hydra", "defaults", "name")}
        key = [plain, {"/".join(k): int(v) for k, v in photos.items()}]
        if json.dumps(key) in done:
            rows.append((change, done[json.dumps(key)]["out"]))
            continue
        if time.time() - t > 60 * args.minutes:
            print("time is up; run again for the rest")
            break
        if cfg.kernel_km != km:
            (grid, kernel), km = prepare(cfg.kernel_km), cfg.kernel_km
        out = run(bank, cfg, grid, kernel, full=False)[0]
        with log.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps({"cfg": key[0], "photos": key[1], "out": out}, default=float) + "\n")
        rows.append((change, out))
        print(change or "(base)", json.dumps(out, default=float), flush=True)
    target = "everyday" if "everyday" in rows[0][1] else "road"
    rows.sort(key=lambda r: -r[1][target]["val"]["log_score"])
    print(f"\n{target} val, best first: log score, head alone, neighbours alone, right country, median km, train minus val")
    for change, out in rows:
        r = out[target]
        a = r["tuned_on_itself"]["alone"]
        print(f"{r['val']['log_score']:.3f}  {a['head']:.3f}  {a['neighbours']:.3f}  {100 * r['val']['right']:.1f}%  "
              f"{r['val']['median_km']:.0f}  {r['gap']['points']:+.1f} (head {r['gap']['head_alone_points']:+.1f})  {change or '(base)'}")


if __name__ == "__main__":
    main()
