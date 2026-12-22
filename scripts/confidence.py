"""How honest the fused map's confidence is, and when it should say "not sure".

The bars are chosen on the tune halves and checked on the test halves. Reads
the per-photo scores saved by scripts/fuse.py; writes results/confidence.json.

Usage: uv run python scripts/confidence.py
"""

import json

import pandas as pd

from astrolabe.calibrate import calibration_gap, reliability, threshold_for
from astrolabe.datasets import BLURRED, DATASETS, ROOT

CONFIDENT, FAIR = 0.9, 0.7  # how often "confident" and "fairly sure" answers should name the right country


def main() -> None:
    out = {}
    for ds in DATASETS:
        df = pd.read_csv(BLURRED / f"fused_scores_{ds}.csv", keep_default_na=False)
        df["ok"] = df["guess"] == df["country"]
        tune, test = df[df["half"] == "tune"], df[df["half"] == "test"]
        r = {"gap_test": calibration_gap(test["conf"], test["ok"]), "bands_test": reliability(test["conf"], test["ok"])}
        for word, target in (("confident", CONFIDENT), ("fairly sure", FAIR)):
            bar = threshold_for(tune["conf"], tune["ok"], target)
            hit = test[test["conf"] >= bar] if bar is not None else test.iloc[:0]
            r[word] = {"target": target, "bar": bar, "share_of_test": len(hit) / len(test),
                       "right_on_test": float(hit["ok"].mean()) if len(hit) else None}
        out[ds] = r
        print(ds, json.dumps({k: v for k, v in r.items() if k != "bands_test"}, indent=1))
    (ROOT / "results" / "confidence.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
