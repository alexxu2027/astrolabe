"""What each thing in a photo suggests on its own, for the animated explainer.

Grounding DINO finds things from a list of words; StreetCLIP then names a country for each cut-out alone. This doesn't
say what moved the published answer: that model looks at the whole scene. It shows what each piece looks like by itself.

Adds data/blurred/evidence/<id>_pieces.json (local only). Usage: uv run python scripts/pieces.py --id 1457788294571509
"""

import argparse
import json

import numpy as np
import pandas as pd
import torch
from PIL import Image

from astrolabe.borders import NE_RAW
from astrolabe.countries import CountryLookup
from astrolabe.datasets import BLURRED, ROOT, Photos, get
from astrolabe.detect import Detector

# (words for the finder, the name shown)
WORDS = {"utility pole": "utility pole", "palm tree": "palm tree", "road sign": "road sign", "car": "car", "wall": "wall",
         "house roof": "roof",
         "hill": "hills", "bushes": "bushes", "plastic bollard": "bollard", "road marking": "road"}
SURE = 0.28


def regions(codes) -> np.ndarray:
    """Each country's part of the world, as Natural Earth names it; West and Central Africa are one."""
    f = json.loads(NE_RAW.read_text(encoding="utf-8"))["features"]
    at = {q[k]: q["SUBREGION"] for q in (x["properties"] for x in f) for k in ("ISO_A2_EH", "ISO_A2") if len(q[k]) == 2}
    at |= {"GF": "South America", "GP": "Caribbean", "MQ": "Caribbean", "BQ": "Caribbean", "RE": "Eastern Africa", "YT": "Eastern Africa",
           "SJ": "Northern Europe", "CX": "South-Eastern Asia", "CC": "South-Eastern Asia"}
    one = {"Western Africa": "West and Central Africa", "Middle Africa": "West and Central Africa"}
    missing = [c for c in codes if c not in at]
    if missing:
        print("no region:", missing)
    return np.array([one.get(at.get(c, "?"), at.get(c, "?")) for c in codes])


def overlap(a, b) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    area = lambda q: (q[2] - q[0]) * (q[3] - q[1])
    return w * h / min(area(a), area(b))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    a = ap.parse_args()
    torch.set_num_threads(4)
    ds = get("osv5m")
    sample = pd.read_csv(ds.sample, dtype={"id": str}, keep_default_na=False)
    im = Photos(ds).open(a.id, sample.set_index("id").loc[a.id, "path"]).convert("RGB")
    W, H = im.size
    kept = []
    for name, sure, *box in Detector(list(WORDS))(im, SURE):
        d = {"what": WORDS[name], "found": round(sure, 2), "box": box}
        x0, y0, x1, y1 = d["box"]
        if (x1 - x0) * (y1 - y0) > 0.5 * W * H or max(x1 - x0, y1 - y0) < 14:
            continue  # the whole scene, or too small to judge
        if any(k["what"] == d["what"] and overlap(k["box"], d["box"]) > 0.6 for k in kept):
            continue
        kept.append(d)
    from astrolabe.priors.streetclip_prior import StreetCLIPPrior

    prior = StreetCLIPPrior(CountryLookup(ROOT / "data" / "osv5m" / "test.csv", exclude_ids=sample["id"]))
    crops = []
    for d in kept:  # a square with some room around the thing, as the model expects squares
        x0, y0, x1, y1 = d["box"]
        s, cx, cy = max(x1 - x0, y1 - y0, 64) * 1.15, (x0 + x1) / 2, (y0 + y1) / 2
        s = min(s, H)
        left, top = min(max(cx - s / 2, 0), W - s), min(max(cy - s / 2, 0), H - s)
        crops.append(im.crop([round(v) for v in (left, top, left + s, top + s)]))
    # the prompt's own leaning: what the model says to plain grey and to noise
    noise = np.random.default_rng(0).integers(0, 255, (336, 336, 3), np.uint8)
    blank = [Image.new("RGB", (336, 336), (128, 128, 128)), Image.fromarray(noise)]
    p = prior.country_probs(prior.encoder.encode(crops + blank + [im])[1])
    where = regions([str(c) for c in prior.codes])
    share = lambda q: sorted(((str(w), round(float(q[where == w].sum()), 3)) for w in np.unique(where)), key=lambda x: -x[1])[:3]
    for d, q in zip(kept, p):
        d["regions"] = share(q)
        d["top"] = [[str(prior.codes[i]), round(float(q[i]), 3)] for i in np.argsort(-q)[:5]]
        d["JM"] = round(float(q[list(prior.codes).index("JM")]), 3)
        d["box"] = [round(d["box"][0]), round(d["box"][1]), round(d["box"][2] - d["box"][0]), round(d["box"][3] - d["box"][1])]
        print(f"{d['what']:15s} {d['found']:.2f} {str(d['box']):24s} {d['top'][:2]} {d['regions']}")
    for name, q in zip(("grey", "noise", "whole photo"), p[len(kept):]):
        print(name, [[str(prior.codes[i]), round(float(q[i]), 3)] for i in np.argsort(-q)[:3]], share(q))
    (BLURRED / "evidence" / f"{a.id}_pieces.json").write_text(json.dumps(kept, indent=1) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
