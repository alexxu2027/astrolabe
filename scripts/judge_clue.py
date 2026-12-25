"""Apply docs/clue_rule.md to a clue: fuse.py without it against fuse.py with it, on the test halves.

Usage: uv run python scripts/judge_clue.py --clue drive_side [--tries 1]
For a clue in use, run scripts/fuse.py and scripts/fuse.py --without <clue> first; for a new one, scripts/fuse.py
and scripts/fuse.py --with <clue>. Add the line it prints to docs/clue_rule.md.
"""

import argparse
import datetime

import pandas as pd

from astrolabe.datasets import BLURRED
from astrolabe.keep import gain, keep
from astrolabe.sources import EVERYDAY_ONLY, TRAINED_SOURCES


def compare(ds: str, clue: str, tries: int) -> dict:
    tags = (f"_without_{clue}", "") if clue in TRAINED_SOURCES else ("", f"_with_{clue}")
    a, b = (pd.read_csv(BLURRED / f"fused_scores{tag}_{ds}.csv", dtype={"id": str}, keep_default_na=False).query("half == 'test'")
            for tag in tags)
    m = a.merge(b, on="id", suffixes=("_before", "_after"), validate="one_to_one")
    assert len(m) == len(a) == len(b), "the two runs scored different photos"
    return gain(m["log_score_before"], m["log_score_after"], m["country_before"], m["photographer_before"], tries)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--clue", required=True)
    ap.add_argument("--tries", type=int, default=1, help="how many versions of this clue have been scored, this one included")
    a = ap.parse_args()
    road, every = compare("osv5m", a.clue, a.tries), compare("im2gps3k", a.clue, a.tries)
    ok, why = keep(every, road) if a.clue in EVERYDAY_ONLY else keep(road, every)  # first the photos it is meant for
    show = lambda g: f"{g['gain']:+.3f} ({g['low']:+.3f} to {g['high']:+.3f})"
    print(f"| {datetime.date.today()} | {a.clue} | {a.tries} | {show(road)} | {show(every)} | {'yes' if ok else 'no'} |")
    print("Keep it." if ok else "Leave it out: " + "; ".join(why) + ".")
