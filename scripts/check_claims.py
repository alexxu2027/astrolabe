"""Recompute the figures in docs/ that had no saved source. Writes results/claims.json. Sums only, nothing per photo.

  tries               the clue rule's gains, from the per-photo scores with and without each clue
  seen_photographers  the driving-side gain, split by whether the photographer is in our training photos
  old_split           how many test photos shared a photographer with the tune half before 2026-12-22
  drive_side_photos   photos and countries the first driving-side model trained on (one fewer than the 186,548 it
                      really had: a later rule drops photos within 1 km of a test photo)

Needs the private files in data/ and the manifest in M:/astrolabe. Usage: uv run python scripts/check_claims.py
"""

import json
import zlib

import duckdb
import numpy as np
import pandas as pd
from judge_clue import compare
from omegaconf import OmegaConf

from astrolabe.datasets import BLURRED, DATASETS, ROOT, get
from astrolabe.driveside import load_manifest, split
from astrolabe.halves import photographers
from astrolabe.trainset import BIG


def old_tune(i: str) -> bool:
    return int(i) % 2 == 0 if i.isdigit() else zlib.crc32(i.encode()) % 2 == 0


def main() -> None:
    out = {"tries": {c: {ds: {k: round(v, 4) for k, v in compare(ds, c, 1).items()} for ds in DATASETS}
                     for c in ("drive_side", "poles")}}

    out["old_split"] = {}
    for ds in DATASETS:
        s = pd.read_csv(get(ds).sample, dtype={"id": str}, keep_default_na=False)
        who, tune = photographers(s), np.array([old_tune(i) for i in s["id"]])
        out["old_split"][ds] = {"test_photos": int((~tune).sum()),
                                "share_with_a_tune_photographer": round(float(who[~tune].isin(set(who[tune])).mean()), 3)}

    cfg = OmegaConf.load(ROOT / "conf" / "drive_side.yaml")
    df = load_manifest(BIG / "manifest", 20)  # the first model had 20 shards
    train = df[split(df, list(cfg.held_out), cfg.val_share) == "train"]
    out["drive_side_photos"] = {"photos": len(train), "countries": int(train["country"].nunique())}

    files = (BIG / "manifest" / "*.parquet").as_posix()
    ours = duckdb.sql(f"SELECT DISTINCT creator_username AS who FROM '{files}'").df()["who"].astype(str)

    def read(tag: str) -> pd.DataFrame:
        s = pd.read_csv(BLURRED / f"fused_scores{tag}_osv5m.csv", dtype={"id": str}, keep_default_na=False)
        return s[s["half"] == "test"].set_index("id")

    b, a = read("_without_drive_side"), read("")
    d, seen = a["log_score"] - b["log_score"].loc[a.index], a["photographer"].isin(set(ours))
    out["seen_photographers"] = {w: {"photos": int(m.sum()), "gain": round(float(d[m].mean()), 3)}
                                 for w, m in (("seen", seen), ("not seen", ~seen))}
    (ROOT / "results" / "claims.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
