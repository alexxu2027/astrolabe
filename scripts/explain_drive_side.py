"""Test the driving-side model on countries it never saw, and show where it looks.

1. Accuracy on every held-out photo, per country, with a range that comes from
   resampling whole countries (ten countries is few, so the range is wide).
2. Grad-CAM heatmaps: which parts of the photo push the answer.
3. Two checks on the model and its heatmaps:
   - hide the 20% of the photo the heatmap marks as most important, and compare
     with hiding a random block of the same size elsewhere;
   - black out the bottom strip where dashcams print text. If accuracy holds,
     the text isn't doing the work.

Writes results/drive_side.json, and a picture sheet to <ASTROLABE_BIG>/runs/<name>/.

Usage: uv run python scripts/explain_drive_side.py [--name drive_side] [--limit N] [--cams 600]
"""

import argparse
import json

import cv2
import numpy as np
import pandas as pd
import timm
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from astrolabe.datasets import ROOT
from astrolabe.driveside import DriveSide, grad_cam, left_logit, load_manifest, split, to_input
from astrolabe.trainset import BIG

GRID = (7, 11)  # the network's last layer sees a 224 x 352 photo as 7 x 11 squares


def by_country(df: pd.DataFrame, ok: np.ndarray) -> dict:
    """Mean over countries within each side, then over the sides, so guessing scores 50%."""
    acc = pd.Series(ok, index=df.index).groupby(df["country"]).mean()
    left = df.groupby("country")["drives_left"].first()[acc.index]
    rng = np.random.default_rng(0)
    a, b = acc[left].to_numpy(), acc[~left].to_numpy()
    boot = [(rng.choice(a, len(a)).mean() + rng.choice(b, len(b)).mean()) / 2 for _ in range(4000)]
    return {"accuracy": float((a.mean() + b.mean()) / 2), "range95": np.percentile(boot, [2.5, 97.5]).tolist(),
            "left_countries": float(a.mean()), "right_countries": float(b.mean()),
            "by_country": acc.round(3).to_dict(), "photos": len(df)}


def hide(x: torch.Tensor, cells: torch.Tensor) -> torch.Tensor:
    """Grey out the chosen squares of the grid (mean colour, which is 0 after normalising)."""
    m = torch.nn.functional.interpolate(cells[:, None].float(), size=x.shape[2:], mode="nearest")
    return x * (1 - m)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="drive_side")
    ap.add_argument("--limit", type=int, default=None, help="trial run: only N held-out photos, results not saved")
    ap.add_argument("--cams", type=int, default=600)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    run = BIG / "runs" / args.name
    ck = torch.load(run / "last.pt", map_location="cpu", weights_only=True)
    cfg = OmegaConf.create(ck["cfg"])
    model = timm.create_model(cfg.model, pretrained=False, num_classes=1)
    model.load_state_dict(ck["model"])
    model = model.to(dev, memory_format=torch.channels_last).eval()

    df = load_manifest(BIG / "manifest")
    df = df[split(df, list(cfg.held_out), cfg.val_share) == "held_out"].reset_index(drop=True)
    if args.limit:
        df = df.sample(args.limit, random_state=0).reset_index(drop=True)
    data = DriveSide(df, BIG / "train320", cfg.height, cfg.width, train=False)
    truth = df["drives_left"].to_numpy()

    full, nostrip = [], []
    strip = int(0.88 * cfg.height)
    with torch.no_grad():
        for x, _ in DataLoader(data, batch_size=64, num_workers=0 if args.limit else 4):
            x = to_input(x, dev)
            y = x.clone()
            y[:, :, strip:] = 0
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                full.append(left_logit(model, x).float().cpu())
                nostrip.append(left_logit(model, y).float().cpu())
    s, sn = torch.cat(full).numpy(), torch.cat(nostrip).numpy()
    ok = (s > 0) == truth
    report = {"epoch": ck["epoch"], "held_out": by_country(df, ok), "bottom_strip_hidden": by_country(df, (sn > 0) == truth)}
    report["by_confidence"] = [
        {"surest_share": q, "accuracy": float(ok[np.abs(s) >= np.quantile(np.abs(s), 1 - q)].mean())} for q in (0.1, 0.25, 0.5, 1.0)]

    pick = df.sample(min(args.cams, len(df)), random_state=1).index.to_numpy()
    k, rng = round(0.2 * GRID[0] * GRID[1]), np.random.default_rng(0)
    drop, heat = {"heatmap": [], "random": []}, np.zeros(GRID)
    cams = {}
    for start in range(0, len(pick), 32):
        idx = pick[start:start + 32]
        x = to_input(torch.stack([data[i][0] for i in idx]), dev)
        base, cam = grad_cam(model, x)
        heat += cam.sum(0).cpu().numpy()
        top = torch.zeros(len(idx), cam[0].numel(), device=dev).scatter_(1, cam.flatten(1).topk(k).indices, 1).view_as(cam)
        # The same shape moved elsewhere, so both hide one equally sized, equally scattered area.
        rand = torch.stack([torch.roll(t, (int(rng.integers(1, GRID[0])), int(rng.integers(1, GRID[1]))), (0, 1)) for t in top])
        sign = torch.where(base > 0, 1.0, -1.0)
        with torch.no_grad():
            for name, m in (("heatmap", top), ("random", rand)):
                drop[name].append(((base - left_logit(model, hide(x, m)).float()) * sign).cpu())
        cams.update({int(i): c for i, c in zip(idx, cam.cpu().numpy())})
    d = {n: torch.cat(v).numpy() for n, v in drop.items()}
    report["hiding_20_percent"] = {
        "photos": len(pick), "mean_drop_in_evidence": {n: float(v.mean()) for n, v in d.items()},
        "mean_evidence": float(np.abs(s[pick]).mean()), "heatmap_hurts_more_share": float((d["heatmap"] > d["random"]).mean())}
    report["average_heatmap"] = (heat / heat.sum()).round(4).tolist()
    print(json.dumps({**report, "average_heatmap": "saved"}, indent=1))

    # Sheet: surest right answers, surest mistakes, and the least sure, one row each; photo above its heatmap.
    order = pick[np.argsort(-np.abs(s[pick]))]
    rows = [order[ok[order]][:30:5], order[~ok[order]][:6], order[-6:]]
    tiles = []
    for row in rows:
        a, b = [], []
        for i in row:
            im = data[i][0].numpy().transpose(1, 2, 0)[:, :, ::-1].copy()
            c = cv2.resize(cams[int(i)], (cfg.width, cfg.height), interpolation=cv2.INTER_CUBIC)
            c = np.uint8(255 * np.clip(c / max(c.max(), 1e-6), 0, 1))
            b.append(cv2.addWeighted(im, 0.55, cv2.applyColorMap(c, cv2.COLORMAP_INFERNO), 0.45, 0))
            label = f"{df.country[i]} drives {'L' if truth[i] else 'R'}, says {'L' if s[i] > 0 else 'R'}"
            cv2.rectangle(im, (0, 0), (215, 22), (0, 0, 0), -1)
            cv2.putText(im, label, (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
            a.append(im)
        blank = np.zeros((cfg.height, cfg.width, 3), np.uint8)
        a += [blank] * (6 - len(a))
        b += [blank] * (6 - len(b))
        tiles += [np.hstack(a), np.hstack(b)]
    sheet = run / ("heatmaps_trial.jpg" if args.limit else "heatmaps.jpg")
    cv2.imwrite(str(sheet), np.vstack(tiles), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(sheet)
    if not args.limit:
        (ROOT / "results" / "drive_side.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
