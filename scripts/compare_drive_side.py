"""What was each choice worth? Driving-side models compared on the same photos from the ten countries none of them saw.

Always the held-out photos of the first 20 shards, so models trained on more
photos answer the same questions. Accuracy is averaged over countries, then
over the two sides (guessing gets 50%). Each difference from the first model
comes with a 95% range from redrawing whole countries within each side.

Usage: uv run python scripts/compare_drive_side.py drive_side drive_side_no_mirror ...
Writes results/drive_side_compare.json.
"""

import json
import sys

import numpy as np
import timm
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from astrolabe.datasets import ROOT
from astrolabe.driveside import DriveSide, by_country, left_logit, load_manifest, to_input
from astrolabe.trainset import BIG


@torch.no_grad()
def answers(run: str, df, dev: str) -> np.ndarray:
    ck = torch.load(BIG / "runs" / run / "last.pt", map_location="cpu", weights_only=True)
    cfg = OmegaConf.create(ck["cfg"])
    assert cfg.get("fold") is None and set(df["country"]) <= set(cfg.held_out), f"{run} may have seen these countries"
    assert ck["epoch"] == cfg.epochs - 1, f"{run} is not finished"
    model = timm.create_model(cfg.model, pretrained=False, num_classes=1)
    model.load_state_dict(ck["model"])
    model = model.to(dev, memory_format=torch.channels_last).eval()
    out = []
    for x, _ in DataLoader(DriveSide(df, BIG / "train320", cfg.height, cfg.width, False), batch_size=96, num_workers=3):
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            out.append(left_logit(model, to_input(x, dev)).float().cpu())
    return torch.cat(out).numpy()


def difference(df, ok, ref) -> dict:
    """Gain over the reference, with the same countries redrawn for both."""
    per = (df.assign(d=ok.astype(float) - ref.astype(float)).groupby("country")
           .agg(d=("d", "mean"), left=("drives_left", "first")))
    a, b = per["d"][per["left"]].to_numpy(), per["d"][~per["left"]].to_numpy()
    rng = np.random.default_rng(0)
    boot = [(rng.choice(a, len(a)).mean() + rng.choice(b, len(b)).mean()) / 2 for _ in range(4000)]
    return {"gain": float((a.mean() + b.mean()) / 2), "range95": np.percentile(boot, [2.5, 97.5]).tolist(),
            "countries_better": int((per["d"] > 0).sum()), "countries": len(per)}


def main() -> None:
    runs = sys.argv[1:]
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    held = OmegaConf.load(ROOT / "conf" / "drive_side.yaml").held_out
    df = load_manifest(BIG / "manifest", 20)
    df = df[df["country"].isin(list(held))].reset_index(drop=True)
    y, out, ref = df["drives_left"].to_numpy(bool), {}, None
    for run in runs:
        ok = (answers(run, df, dev) > 0) == y
        r = by_country(df, ok)
        out[run] = {k: r[k] for k in ("accuracy", "range95", "photos", "by_country")}
        if ref is None:
            ref = ok
        else:
            out[run]["against_" + runs[0]] = difference(df, ok, ref)
        print(run, json.dumps({k: v for k, v in out[run].items() if k != "by_country"}), flush=True)
    (ROOT / "results" / "drive_side_compare.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
