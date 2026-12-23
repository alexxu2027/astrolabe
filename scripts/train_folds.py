"""Train five driving-side models, each skipping a different fifth of the countries.

Together they give every photo an answer from a model that never saw its
country, which is what docs/clue_rule.md judges the clue on. About 80 minutes
each on the 3050. Safe to stop and restart: finished models are skipped and a
stopped one resumes from its last finished pass.

Then each model answers for the countries it skipped, and the pooled result
goes to results/drive_side_folds.json.

Usage: uv run python scripts/train_folds.py [--only 0 1]
       uv run python scripts/train_folds.py --trial    two small steps per model on the processor, nothing saved
"""

import argparse
import json
import os
import subprocess
import sys

import numpy as np
import timm
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from astrolabe.calibrate import fit_temperature
from astrolabe.datasets import ROOT
from astrolabe.driveside import DriveSide, by_country, held_out_countries, left_logit, load_manifest, to_input, weights
from astrolabe.trainset import BIG

K = 5
name = "drive_side_f{}".format


def finished(i: int) -> bool:
    f = BIG / "runs" / name(i) / "history.json"
    epochs = OmegaConf.load(ROOT / "conf" / "drive_side.yaml").epochs
    return f.exists() and len(json.loads(f.read_text(encoding="utf-8"))) >= epochs


def train(i: int, trial: bool) -> None:
    cmd = [sys.executable, "scripts/train_drive_side.py", f"name={name(i)}", f"fold={i}", f"folds={K}"]
    env = dict(os.environ)
    if trial:
        cmd += ["max_steps=2", "batch=2", "val_max=8", "workers=0", "name=trial"]
        cmd.remove(f"name={name(i)}")
        env["CUDA_VISIBLE_DEVICES"] = ""
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)


@torch.no_grad()
def answers(i: int, df, dev: str):
    """Model i's evidence for driving on the left, for the photos from countries it never saw."""
    file = BIG / "runs" / name(i) / "last.pt"
    ck = torch.load(file, map_location="cpu", weights_only=True)
    cfg = OmegaConf.create(ck["cfg"])
    assert cfg.fold == i and cfg.folds == K
    d = df[df["country"].isin(held_out_countries(df, cfg))]
    saved = file.with_name("answers.npz")  # so a stopped run doesn't redo finished models
    made_from, ids = file.stat().st_mtime_ns, d["id"].to_numpy(dtype=str)
    if saved.exists():
        with np.load(saved) as z:
            if int(z["made_from"]) == made_from and np.array_equal(z["ids"], ids):
                return d.index, z["logit"]
    model = timm.create_model(cfg.model, pretrained=False, num_classes=1)
    model.load_state_dict(ck["model"])
    model = model.to(dev, memory_format=torch.channels_last).eval()
    out = []
    for x, _ in DataLoader(DriveSide(d, BIG / "train320", cfg.height, cfg.width, False), batch_size=96, num_workers=3):
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            out.append(left_logit(model, to_input(x, dev)).float().cpu())
    logit = torch.cat(out).numpy()
    tmp = saved.with_name("answers.part.npz")
    np.savez(tmp, made_from=made_from, ids=ids, logit=logit)
    os.replace(tmp, saved)
    return d.index, logit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=int, nargs="*", default=list(range(K)))
    ap.add_argument("--trial", action="store_true")
    args = ap.parse_args()
    if not args.trial and not torch.cuda.is_available():
        raise SystemExit("No graphics card available.")
    for i in args.only:
        if args.trial or not finished(i):
            print(f"model {i + 1} of {K}", flush=True)
            train(i, args.trial)
    if args.trial or not all(finished(i) for i in range(K)):
        return

    df = load_manifest(BIG / "manifest")
    df["logit"] = np.nan
    for i in range(K):
        idx, s = answers(i, df, "cuda")
        assert df.loc[idx, "logit"].isna().all()
        df.loc[idx, "logit"] = s
        print(f"model {i + 1}: {len(idx):,} photos from countries it never saw", flush=True)
    assert df["logit"].notna().all()
    df[["id", "country", "drives_left", "logit"]].to_parquet(BIG / "runs" / "drive_side_folds.parquet", index=False)

    # How far to trust the size of the evidence. Fitted here, on photos no test set shares.
    temperature = fit_temperature(df["logit"], df["drives_left"], weights(df))
    ok = ((df["logit"] > 0) == df["drives_left"]).to_numpy()
    size = df.groupby("country")["id"].transform("size")
    big = (size >= 30).to_numpy()  # a country with a handful of photos has no meaningful accuracy
    sure = df["logit"].abs()
    out = {"all_countries_with_30_photos": by_country(df[big], ok[big]),
           "surest_half": float(ok[sure >= sure.median()].mean()),
           "surest_quarter": float(ok[sure >= sure.quantile(0.75)].mean()), "models": K,
           "temperature": temperature}
    (ROOT / "results" / "drive_side_folds.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out["all_countries_with_30_photos"].items() if k != "by_country"}, indent=2))


if __name__ == "__main__":
    main()
