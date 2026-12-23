"""How well does the scene model read countries it never saw, and is that better than guessing?

Two guesses are compared, both on the same photos. The one written down before
training always names the kind that is commonest in the training countries. The
harder one is told which kind is commonest in the unseen countries themselves.
Ranges come from redrawing whole countries. Writes results/scene.json.

Usage: uv run python scripts/check_scene.py
"""

import json

import numpy as np
import timm
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from astrolabe.datasets import ROOT
from astrolabe.driveside import split, to_input
from astrolabe.scene import KINDS, OUTPUTS, Scenes, load_scenes, usable_codes
from astrolabe.trainset import BIG


def against(right: np.ndarray, guess: np.ndarray, country: np.ndarray) -> dict:
    """Share right for both, over photos, and the range of the difference."""
    names, at = np.unique(country, return_inverse=True)
    n = np.bincount(at)
    d = np.bincount(at, right.astype(float) - guess.astype(float))
    rng = np.random.default_rng(0)
    pick = rng.integers(0, len(names), (4000, len(names)))
    boot = d[pick].sum(1) / n[pick].sum(1)
    return {"guess": float(guess.mean()), "gain": float(d.sum() / n.sum()),
            "range95": np.percentile(boot, [2.5, 97.5]).tolist(), "countries_better": int((d > 0).sum())}


@torch.no_grad()
def main() -> None:
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(BIG / "runs" / "scene" / "last.pt", map_location="cpu", weights_only=True)
    cfg = OmegaConf.create(ck["cfg"])
    assert ck["epoch"] == cfg.epochs - 1, "the scene model is not finished"
    df = load_scenes(BIG / "manifest")
    part = split(df, list(cfg.held_out), cfg.val_share)
    train = df[part == "train"]
    usable = usable_codes(train, cfg.min_photos)
    d = df[part == "held_out"]
    d = d.sample(min(cfg.val_max, len(d)), random_state=0).reset_index(drop=True)  # as in training
    model = timm.create_model(cfg.model, pretrained=False, num_classes=OUTPUTS)
    model.load_state_dict(ck["model"])
    model = model.to(dev, memory_format=torch.channels_last).eval()
    out, ys = [], []
    for x, y in DataLoader(Scenes(d, BIG / "train320", cfg.height, cfg.width, False, usable), batch_size=96, num_workers=2):
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            out.append(model(to_input(x, dev)).float().cpu())
        ys.append(y)
    s, y = torch.cat(out).numpy(), torch.cat(ys).numpy()

    res, at, country = {"photos": len(d), "countries": sorted(d["country"].unique())}, 0, d["country"].to_numpy()
    for j, (k, n) in enumerate(KINDS.items()):
        t, have = y[:, j].astype(int), y[:, j] >= 0
        allowed = np.full(n, -np.inf)
        allowed[usable[k]] = 0
        right = (s[have, at:at + n] + allowed).argmax(1) == t[have]
        at += n
        train_top = int(train[k][train[k].isin(usable[k])].mode()[0])
        here_top = int(np.bincount(t[have]).argmax())
        res[k] = {"accuracy": float(right.mean()), "photos": int(have.sum()),
                  "commonest_in_training": against(right, t[have] == train_top, country[have]),
                  "commonest_in_these_countries": against(right, t[have] == here_top, country[have])}
    # Distance to the sea, in powers of ten: is it closer than one fixed guess, the middle of these photos?
    err, mid = np.abs(s[:, -1] - y[:, -1]), np.abs(y[:, -1] - np.median(y[:, -1]))
    res["sea"] = {"typical_error_log10": float(np.median(err)), "one_fixed_guess": float(np.median(mid)),
                  "closer_than_fixed_guess": float((err < mid).mean())}
    (ROOT / "results" / "scene.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
