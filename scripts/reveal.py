"""What the driving-side model thinks while a photo is uncovered bit by bit, for the animated explainer.

The photo starts hidden, and the parts its heatmap marks are uncovered first. The same model as in the published scores
(the one that never trained on the photo's country) answers at every stage. Checks: with a grey and with a blurred cover, and
uncovering in the opposite order, weakest parts first. Runs on the processor.

Adds data/blurred/evidence/<id>_reveal.npz (local only). Usage: uv run python scripts/reveal.py --id 1457788294571509
"""

import argparse
import json

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image

from astrolabe.datasets import BLURRED, ROOT, Photos, get
from astrolabe.driveside import country_folds, left_logit, load_fold_models, load_manifest, prepare, to_input
from astrolabe.trainset import BIG

STAGES = 49


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    a = ap.parse_args()
    ds = get("osv5m")
    row = pd.read_csv(ds.sample, dtype={"id": str}, keep_default_na=False).set_index("id").loc[a.id]
    im = np.asarray(Photos(ds).open(a.id, row["path"]).convert("RGB"))
    h, w = im.shape[:2]
    with np.load(BLURRED / "evidence" / f"{a.id}.npz") as z:
        cam, whole = z["cam"], float(z["logit"][0])
    # a slope towards the strongest part, so that places with little or no signal are uncovered from there outwards
    heat = cv2.GaussianBlur(cv2.resize(cam / cam.max(), (w, h), interpolation=cv2.INTER_LINEAR), (0, 0), w / 30)
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = np.unravel_index(heat.argmax(), heat.shape)
    heat = heat - 0.15 * np.hypot((xx - cx) / w, (yy - cy) / h)
    rank = heat.ravel().argsort().argsort().reshape(h, w) / (h * w - 1)  # 1: strongest
    shares = np.linspace(0, 1, STAGES) ** 1.5  # small steps first
    grey = np.broadcast_to(im.reshape(-1, 3).mean(0).round().astype(np.uint8), im.shape)
    soft = cv2.GaussianBlur(im, (0, 0), 32)
    photos = []
    for fill in (grey, soft):
        for order in (rank, 1 - rank):
            for s in shares:
                m = (order >= 1 - s) & (s > 0)
                m = cv2.GaussianBlur(m.astype(np.float32), (0, 0), 4)[..., None]
                photos.append(Image.fromarray((im * m + fill * (1 - m)).round().astype(np.uint8)))
    torch.set_num_threads(4)
    folds = country_folds(load_manifest(BIG / "manifest"), 5)
    skipped = [k for k, f in enumerate(folds) if row["country"] in f][0]
    models, cfg = load_fold_models(BIG / "runs", "cpu")
    x = torch.stack([prepare(p, cfg.height, cfg.width) for p in photos])
    with torch.no_grad():
        z = torch.cat([left_logit(models[skipped], to_input(x[i:i + 16], "cpu")) for i in range(0, len(x), 16)]).numpy()
    warm = json.loads((ROOT / "results" / "drive_side_folds.json").read_text(encoding="utf-8"))["temperature"]
    left = (1 / (1 + np.exp(-z / warm))).reshape(2, 2, STAGES)  # cover (grey, blurred), order (strongest, weakest first), stage
    if abs(float(z[STAGES - 1]) - whole) > 0.05:
        raise SystemExit(f"the whole photo gives {z[STAGES - 1]:.3f}, the evidence run gave {whole:.3f}")
    np.savez_compressed(BLURRED / "evidence" / f"{a.id}_reveal.npz", shares=shares, left=left,
                        rank=cv2.resize(rank.astype(np.float32), (104, 59), interpolation=cv2.INTER_AREA))
    np.set_printoptions(precision=2, suppress=True, linewidth=180)
    print("share uncovered", shares[::4])
    for i, c in enumerate(("grey", "blurred")):
        for j, o in enumerate(("strongest first", "weakest first")):
            print(f"{c:8s} {o:16s}", left[i, j, ::4])


if __name__ == "__main__":
    main()
