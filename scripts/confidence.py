"""How honest the fused map's confidence is, and when it should say "not sure".

Fits one correction curve on the tune halves of both test sets (each counting
equally), then checks it on the test halves. An answer is called "confident"
when its corrected confidence is at least 90% and "fairly sure" from 70%
(why.py). Reads the per-photo scores saved by scripts/fuse.py; writes
results/confidence.json, which holds no per-photo data.

Usage: uv run python scripts/confidence.py
"""

import json

import numpy as np
import pandas as pd

from astrolabe.calibrate import calibration_gap, corrected, fit_confidence, reliability
from astrolabe.datasets import BLURRED, DATASETS, ROOT
from astrolabe.keep import gain
from astrolabe.why import confidence_word


def main() -> None:
    sets = {}
    for ds in DATASETS:
        df = pd.read_csv(BLURRED / f"fused_scores_{ds}.csv", keep_default_na=False)
        sets[ds] = df.assign(ok=df["guess"] == df["country"])
    tune = pd.concat([d[d["half"] == "tune"].assign(ds=ds) for ds, d in sets.items()])
    weights = 1 / tune.groupby("ds")["ok"].transform("size")
    model = fit_confidence(tune["conf"], tune["road_like"], tune["ok"], weights / weights.mean())
    out = {"model": model, "test": {}}
    for ds, d in sets.items():
        t = d[d["half"] == "test"]
        sure = corrected(t["conf"], t["road_like"], model)
        r = {"gap_before": calibration_gap(t["conf"], t["ok"]), "gap_after": calibration_gap(sure, t["ok"]),
             "bands": reliability(sure, t["ok"])}
        words = np.array([confidence_word(p, True) for p in sure])
        for word in ("confident", "fairly sure", "unsure"):
            hit = t[words == word]
            r[word] = {"photos": len(hit), "share": len(hit) / len(t)}
            if len(hit):
                g = gain(np.zeros(len(hit)), hit["ok"], hit["country"], hit["photographer"])
                r[word] |= {"right": g["gain"], "low": g["low"], "high": g["high"]}
        out["test"][ds] = r
        print(ds, json.dumps({k: v for k, v in r.items() if k != "bands"}, indent=1))
    (ROOT / "results" / "confidence.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
