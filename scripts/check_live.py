"""Does the live engine give the published answers? Compares the 24 photos of the page. Prints a table; scores nothing new.

Usage: python scripts/check_live.py [--n 24] [--threads 5]
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from astrolabe.datasets import ROOT, Photos, get
from astrolabe.live import Live


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--threads", type=int, default=5)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    text = (ROOT / "site" / "data.js").read_text(encoding="utf-8")
    items = json.loads(text.split("=", 1)[1].strip().rstrip(";"))["items"][: a.n]
    ds, t = get("osv5m"), time.time()
    path = pd.read_csv(ds.sample, dtype={"id": str}).set_index("id")["path"]
    live, photos, rows = Live(), Photos(ds), []
    print(f"loaded in {time.time() - t:.0f} s", flush=True)
    for it in items:
        r = live.answer(photos.open(it["id"], path[it["id"]]))
        again = live.answer(photos.open(it["id"], path[it["id"]])) if not rows else r
        assert again["p"] == r["p"], "the same photo got two answers"
        rows.append((it["why"]["answer"], it["why"]["conf"], r["country"], r["sure"], r["seconds"]))
        print("{:28s} {:.2f}   {:28s} {:.2f}   {:.1f} s".format(*rows[-1]), flush=True)
    same = np.mean([x[0] == x[2] for x in rows])
    print(f"same country {same:.0%}, certainty differs by {np.mean([abs(x[1] - x[3]) for x in rows]):.3f} on average, "
          f"at most {max(abs(x[1] - x[3]) for x in rows):.3f}; {np.median([x[4] for x in rows]):.1f} s a photo")


if __name__ == "__main__":
    main()
