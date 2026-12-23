"""Train the pole models and their off-pole controls, then check the poles beat the controls.

Ten small runs: five models on pole cut-outs, five on cut-outs of the same size
and height beside the pole. Model k never sees the photographers of fold k and
then answers for them, so every answer is about a photographer the model never
met. Both kinds use the same photos, settings and number of steps. There is no
picking of the best epoch: the last one counts.

Safe to stop and restart: a finished run is skipped, a stopped one resumes at
its last finished epoch. Writes ASTROLABE_BIG/runs/poles/ and, once all ten are
done, results/poles_check.json with the verdict on the bar in docs/plan_poles.md.

Usage: uv run python scripts/train_poles.py
       uv run python scripts/train_poles.py --trial 1    two steps on the processor with N shards, nothing saved
"""

import argparse
import json
import math
import os
import time

import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from omegaconf import OmegaConf
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from astrolabe.datasets import ROOT
from astrolabe.driveside import to_input
from astrolabe.keep import gain
from astrolabe.pins import MODELS
from astrolabe.poles import FOLDS, Cuts, load_cuts, log_ratio, per_photo
from astrolabe.trainset import BIG

RUNS = BIG / "runs" / "poles"
KINDS = {"pole": False, "beside": True}
MIN_LEAD = 0.10  # the bar: how much more probability than the control, as a log (0.10 is about 10% more)


def counts(train: pd.DataFrame, codes: list[str]) -> np.ndarray:
    return train["country"].value_counts().reindex(codes, fill_value=0).to_numpy()


def save(obj, file) -> None:
    torch.save(obj, file.with_suffix(".tmp"))
    os.replace(file.with_suffix(".tmp"), file)


@torch.no_grad()
def answer(model, loader, dev) -> np.ndarray:
    model.eval()
    out = []
    for x, _ in loader:
        with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
            out.append(model(to_input(x, dev)).float().cpu())
    return torch.cat(out).numpy()


def train(kind: str, fold: int, d: pd.DataFrame, codes: list[str], cfg, dev: str, trial: bool) -> None:
    run = RUNS / f"{kind}_{fold}"
    if (run / "answers.npz").exists():
        return
    mine, theirs = d[d["fold"] != fold], d[d["fold"] == fold]
    assert not set(mine["who"]) & set(theirs["who"])
    torch.manual_seed(cfg.seed + fold)  # the same start for the pole model and its control
    hub = f"timm/{cfg.model}"
    model = timm.create_model(cfg.model, pretrained=True, num_classes=len(codes), drop_path_rate=0.1,
                              pretrained_cfg_overlay={"hf_hub_id": f"{hub}@{MODELS[hub]}"})
    model = model.to(dev, memory_format=torch.channels_last)
    head = [p for n, p in model.named_parameters() if n.startswith("head")]
    body = [p for n, p in model.named_parameters() if not n.startswith("head")]
    opt = torch.optim.AdamW([{"params": body, "lr": cfg.backbone_lr}, {"params": head, "lr": cfg.lr}],
                            weight_decay=cfg.weight_decay, fused=dev == "cuda")
    steps = len(mine) // cfg.batch
    total, warm = steps * cfg.epochs, max(1, int(cfg.warmup * steps * cfg.epochs))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min((i + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(1, max(0, i - warm) / max(1, total - warm))))))
    made_with = OmegaConf.to_yaml(cfg) + ",".join(codes) + f" {len(mine)} {len(theirs)}"
    first, last = 0, run / "last.pt"
    if last.exists() and not trial:
        ck = torch.load(last, map_location="cpu", weights_only=True)
        if ck["made_with"] != made_with:
            raise SystemExit(f"{last} was made with other settings or photos")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        first = ck["epoch"] + 1
    data = lambda rows, t: Cuts(rows, codes, cfg.height, cfg.width, t, KINDS[kind])
    workers = 0 if trial else cfg.workers
    tb = None if trial else SummaryWriter(run / "tb")
    for epoch in range(first, cfg.epochs):
        g = torch.Generator().manual_seed(cfg.seed * 1000 + epoch)
        loader = DataLoader(data(mine, True), batch_size=cfg.batch, shuffle=True, drop_last=True, generator=g,
                            num_workers=workers, pin_memory=dev == "cuda")
        model.train()
        total_loss, t = 0.0, time.time()
        for i, (x, y) in enumerate(loader):
            with torch.autocast(dev, dtype=torch.bfloat16, enabled=dev == "cuda"):
                logit = model(to_input(x, dev))
            loss = F.cross_entropy(logit.float(), y.to(dev), label_smoothing=cfg.smoothing)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total_loss += loss.detach()
            if trial and i == 1:
                print(f"{kind} {fold}: loss {float(total_loss) / 2:.2f}")
                return
        mean = float(total_loss) / steps
        if not math.isfinite(mean):
            raise SystemExit("loss is not finite")
        tb.add_scalar("train/loss", mean, epoch)
        print(f"{kind} {fold} epoch {epoch}: loss {mean:.3f}, {steps * cfg.batch / (time.time() - t):.0f} cut-outs/s", flush=True)
        save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": epoch,
              "made_with": made_with}, last)
    tb.close()
    out = answer(model, DataLoader(data(theirs, False), batch_size=96, num_workers=workers), dev)
    save({"model": model.state_dict(), "codes": codes, "seen": counts(mine, codes).tolist(), "fold": fold,
          "cfg": OmegaConf.to_yaml(cfg)}, run / "final.pt")
    np.savez(run / "answers.part.npz", ids=theirs["id"].to_numpy(dtype=str), logits=out, seen=counts(mine, codes))
    os.replace(run / "answers.part.npz", run / "answers.npz")
    last.unlink()


def temperature(parts: list[tuple[np.ndarray, np.ndarray]], y: list[np.ndarray]) -> float:
    """The number to divide by so the true country gets the most probability over all five models' answers."""
    from scipy.optimize import minimize_scalar

    def loss(log_t):
        got = [log_ratio(z, seen, np.exp(log_t))[np.arange(len(t)), t] for (z, seen), t in zip(parts, y)]
        return -np.concatenate(got).mean()

    return float(np.exp(minimize_scalar(loss, bounds=(-2, 3), method="bounded").x))


def check(d: pd.DataFrame, codes: list[str]) -> dict:
    """The pole models against their controls, photo by photo."""
    number = {c: k for k, c in enumerate(codes)}
    photos = d.drop_duplicates("id").set_index("id")
    scores, out = {}, {}
    for kind in KINDS:
        parts, y, ids = [], [], []
        for f in range(FOLDS):
            with np.load(RUNS / f"{kind}_{f}" / "answers.npz") as z:
                parts.append((z["logits"], z["seen"]))
                ids.append(z["ids"])
            assert (photos.loc[ids[-1], "fold"] == f).all()
            y.append(photos.loc[ids[-1], "country"].map(number).to_numpy())
        t = temperature(parts, y)
        rows = []
        for i, (z, seen) in zip(ids, parts):
            names, v = per_photo(i, log_ratio(z, seen, t))
            truth = photos.loc[names, "country"].map(number).to_numpy()
            rank = (v > v[np.arange(len(v)), truth][:, None]).sum(1)
            rows.append(pd.DataFrame({"score": v[np.arange(len(v)), truth], "top1": rank == 0, "top5": rank < 5}, index=names))
        scores[kind] = pd.concat(rows)
        out[kind] = {"temperature": t, "log_ratio": float(scores[kind]["score"].mean()),
                     "right_first": float(scores[kind]["top1"].mean()), "right_in_five": float(scores[kind]["top5"].mean())}
    a, b = scores["beside"], scores["pole"].loc[scores["beside"].index]
    who, country = photos.loc[a.index, "who"], photos.loc[a.index, "country"]
    lead = gain(a["score"], b["score"], country, who)
    rest = (who != who.value_counts().index[0]).to_numpy()
    out["lead"] = lead
    out["lead_without_busiest_photographer"] = gain(a["score"][rest], b["score"][rest], country[rest], who[rest])
    out["pole_alone"] = gain(np.zeros(len(b)), b["score"], country, who)
    out["busiest_photographer_share"] = float(1 - rest.mean())
    out["countries_it_can_name"] = len(codes)
    out["passes"] = bool(lead["gain"] >= MIN_LEAD and lead["low"] > 0 and out["pole_alone"]["low"] > 0)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial", type=int, default=0)
    args = ap.parse_args()
    cfg = OmegaConf.load(ROOT / "conf" / "poles.yaml")
    dev = "cpu" if args.trial else "cuda"
    if args.trial:
        cfg.batch = 2
    elif not torch.cuda.is_available():
        raise SystemExit("No graphics card available.")
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    d = load_cuts(args.trial or cfg.shards)
    d = d[d["c0"].notna()].reset_index(drop=True)  # both kinds of model learn from the same photos
    codes = sorted(d["country"].unique())
    print(f"{len(d):,} cut-outs, {d['id'].nunique():,} photos, {d['who'].nunique():,} photographers, {len(codes)} countries; "
          f"cut-outs per fold {d['fold'].value_counts().sort_index().tolist()}", flush=True)
    for fold in range(1 if args.trial else FOLDS):
        for kind in KINDS:
            if not args.trial:
                (RUNS / f"{kind}_{fold}").mkdir(parents=True, exist_ok=True)
            train(kind, fold, d, codes, cfg, dev, bool(args.trial))
    if args.trial:
        return
    out = check(d, codes)
    (ROOT / "results" / "poles_check.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
