"""Which photos have any writing in them? EasyOCR's text finder, about 0.2 s a photo. Local only, resumable.

Step A of docs/plan_spots.md: could the slow reading skip the others? No: on 2026-12-28 it kept only 142 of 157 practice
photos with a listed name (90%, mark 95%), so every photo is read. Saves only the number of text boxes per photo.

--check  how many old practice photos with a usable name this would lose: all of them, and 600 others for the time saved

Usage: python scripts/gpu.py --ram 6 -- python scripts/find_text.py --set spots
"""

import argparse
import json
import time

import numpy as np
from ask_vlm import answers, end_last_line, saved
from read_twice import SETS, SIDE, fill, photos

KEEPS = 0.95  # the mark, fixed in the plan


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", nargs="+", default=["spots"], choices=SETS)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    import easyocr
    finder = easyocr.Reader(["en"], gpu=True, recognizer=False, verbose=False)
    named, rest = [], []
    for name in ("names", "names2") if a.check else a.set:
        ids, show = photos(name)
        if a.check:
            from judge_names import readings, usable
            got, at = usable(readings(name))
            good = {i for i, v in got.items() if any(len(at[n]) for _, n in v)}
            others = [i for i in ids if i not in good]
            ids = sorted(good) + [others[k] for k in np.random.default_rng(0).permutation(len(others))[:300]]
        f = answers(name, "easyocr", "text", SIDE)
        f.parent.mkdir(parents=True, exist_ok=True)
        end_last_line(f)
        done, t = saved(f), time.time()
        todo = [i for i in ids if i not in done]
        with f.open("a", encoding="utf-8") as out:
            for i in todo:
                flat, free = finder.detect(np.asarray(fill(show(i))))
                done[i] = len(flat[0]) + len(free[0])
                out.write(json.dumps({"id": i, "answer": done[i]}) + "\n")
        print(f"{name}: {len(todo)} photos, {(time.time() - t) / max(len(todo), 1):.2f} s each; "
              f"writing in {np.mean([done[i] > 0 for i in ids]):.0%}", flush=True)
        if a.check:
            named += [done[i] > 0 for i in ids if i in good]
            rest += [done[i] > 0 for i in ids if i not in good]
    if a.check:
        print(f"keeps {sum(named)} of {len(named)} photos with a listed name ({np.mean(named):.1%}, mark {KEEPS:.0%}: "
              f"{'PASSES' if np.mean(named) >= KEEPS else 'MISSES'}) and {np.mean(rest):.0%} of the others")


if __name__ == "__main__":
    main()
