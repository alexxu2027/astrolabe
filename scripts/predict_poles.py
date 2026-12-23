"""The pole models' answers for a test set. Only runs once the pole check has passed.

Finds poles as in training (same detector, wording, certainty and size), cuts
them out and asks the one model that never saw the photo's photographer. Saves
data/blurred/poles/<dataset>.parquet (local only): per photo the number of
poles used and, per country, how much better it explains them than an average
country does, as a log. The boxes are kept next to it, so a second run is quick.

Usage: uv run python scripts/predict_poles.py --dataset {osv5m,im2gps3k}
"""

import argparse
import json

import numpy as np
import pandas as pd
import timm
import torch
from object_trial import ASK, LOWEST
from omegaconf import OmegaConf

from astrolabe.datasets import BLURRED, DATASETS, ROOT, SEALED, Photos, get
from astrolabe.driveside import to_input
from astrolabe.halves import photographers
from astrolabe.poles import FOLDS, answers_for, cut, cut_boxes, fold_of, log_ratio
from astrolabe.trainset import BIG

HEIGHT = 512  # px; the training photos' height, so "96 px tall" means the same thing here


def at_height(im):
    return im if im.height == HEIGHT else im.resize((max(1, round(im.width * HEIGHT / im.height)), HEIGHT))


def find(ds, rows: pd.DataFrame, file) -> pd.DataFrame:
    """Every pole box in the set's photos. The file appears only when all photos are done."""
    if file.exists():
        b = pd.read_parquet(file)
        if b.attrs.get("ids") == rows["id"].tolist():
            return b
    from astrolabe.detect import Detector

    detector, photos, out = Detector(list(ASK), half=True), Photos(ds), []
    for i, path in zip(rows["id"], rows["path"]):
        im = at_height(photos.open(i, path).convert("RGB"))
        out += [(i, sure, *box, im.width, im.height) for phrase, sure, *box in detector(im, LOWEST) if ASK[phrase] == "pole"]
    b = pd.DataFrame(out, columns=["id", "score", "x0", "y0", "x1", "y1", "width", "height"])
    b.attrs["ids"] = rows["id"].tolist()
    b.to_parquet(file.with_suffix(".tmp"), index=False)
    file.with_suffix(".tmp").replace(file)
    return b


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=[*DATASETS, *SEALED])
    args = ap.parse_args()
    f = ROOT / "results" / "poles_check.json"
    if not f.exists() or not json.loads(f.read_text(encoding="utf-8"))["passes"]:
        raise SystemExit("The pole check hasn't passed, so test photos are off limits (docs/plan_poles.md).")
    t = json.loads(f.read_text(encoding="utf-8"))["pole"]["temperature"]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ds = get(args.dataset)
    rows = pd.read_csv(ds.sample, dtype={"id": str}, keep_default_na=False)
    folder = BLURRED / "poles"
    folder.mkdir(parents=True, exist_ok=True)
    cuts = cut_boxes(find(ds, rows, folder / f"{args.dataset}_boxes.parquet"))
    cuts["fold"] = cuts["id"].map(dict(zip(rows["id"], photographers(rows).map(fold_of))))
    path, photos, parts = dict(zip(rows["id"], rows["path"])), Photos(ds), []
    for k in range(FOLDS):
        ck = torch.load(BIG / "runs" / "poles" / f"pole_{k}" / "final.pt", map_location="cpu", weights_only=True)
        assert ck["fold"] == k
        cfg, mine = OmegaConf.create(ck["cfg"]), cuts[cuts["fold"] == k]
        if not len(mine):
            continue
        model = timm.create_model(cfg.model, pretrained=False, num_classes=len(ck["codes"]))
        model.load_state_dict(ck["model"])
        model = model.to(dev, memory_format=torch.channels_last).eval()
        x, last = [], (None, None)
        for i, *box in mine[["id", "x0", "y0", "x1", "y1"]].itertuples(index=False):
            if last[0] != i:
                last = (i, np.asarray(at_height(photos.open(i, path[i]).convert("RGB"))))
            x.append(torch.from_numpy(cut(last[1], box, cfg.height, cfg.width).transpose(2, 0, 1).copy()))
        z = []
        for a in range(0, len(x), 96):
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                z.append(model(to_input(torch.stack(x[a:a + 96]), dev)).float().cpu())
        parts.append((mine["id"].to_numpy(dtype=str), log_ratio(torch.cat(z).numpy(), np.array(ck["seen"]), t), ck["codes"]))
    out = answers_for(rows["id"].tolist(), parts)
    out.to_parquet(folder / f"{args.dataset}.parquet", index=False)
    print(f"{len(out):,} photos, {(out['poles'] > 0).sum():,} with a usable pole")


if __name__ == "__main__":
    main()
