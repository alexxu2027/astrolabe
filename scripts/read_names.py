"""Have the vision-language model copy out the names it can read in tune photos, without guessing the place. Local only.

This is a count, not a clue: how many photos show a business, a street sign or a place name at all?
Photos are asked in one fixed random order, so the first N are a random sample and more can be added later.
Answers go to data/blurred/vlm/<set>/<model>_names_<side>.jsonl and are never committed.

Usage: python scripts/gpu.py -- python scripts/read_names.py --set osv5m im2gps3k --limit 400
"""

import argparse
import json
import sys
import time

import numpy as np
from ask_vlm import TUNE, answers, codes, end_last_line, photos, saved

from astrolabe.trainset import BIG
from astrolabe.vlm import Witness

ASK = """List the writing you can clearly read in this photo, one item per line. Start every line with its kind and a colon:
business: name of a shop, restaurant, hotel, bank, fuel station or company, on a building or sign
logo: a well-known chain you recognise by its logo alone
street: a street name sign or a road number
place: a town, region or landmark name on a sign
other: any other writing

Copy the letters exactly as written. List only what you can see in the photo, and do not guess where it was taken. \
Skip dates and watermarks added to the photo. \
If nothing can be read, answer only: none"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", nargs="+", default=list(TUNE), choices=TUNE)
    ap.add_argument("--model", default="Qwen/Qwen3.5-9B")
    ap.add_argument("--side", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=400)
    ap.add_argument("--minutes", type=float, default=60)
    a = ap.parse_args()
    import torch
    t0 = time.time()
    w = Witness(a.model, codes(), max_pixels=a.side**2, cache_dir=str(BIG / "hf" / "hub"))
    print(f"loaded in {time.time() - t0:.0f} s", flush=True)
    for name in a.set:
        ids, show = photos(name)
        ids = [ids[k] for k in np.random.default_rng(0).permutation(len(ids))][:a.limit]
        f = answers(name, a.model, "names", a.side)
        f.parent.mkdir(parents=True, exist_ok=True)
        end_last_line(f)
        done, n, t1 = saved(f), 0, time.time()
        with f.open("a", encoding="utf-8") as out:
            for i in ids:
                if i in done:
                    continue
                if time.time() - t0 > a.minutes * 60:
                    print(f"{name}: time is up with {len(done) + n} of {len(ids)} done", flush=True)
                    return 3
                im = show(i)
                out.write(json.dumps({"id": i, "size": im.size, "answer": w.write(im, ASK)}, ensure_ascii=False) + "\n")
                out.flush()
                n += 1
        print(f"{name}: {len(done) + n} done, {(time.time() - t1) / max(n, 1):.1f} s a photo, "
              f"peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GB", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
