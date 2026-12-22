"""Train the driving-side model with a hand-written PyTorch loop.

Settings: conf/drive_side.yaml (Hydra). Curves: TensorBoard, under
<ASTROLABE_BIG>/runs/<name>. Checkpoints go there too, and a stopped run
resumes from the last finished epoch.

Usage: uv run python scripts/train_drive_side.py [key=value ...]
"""

import json
import math
import time

import hydra
import numpy as np
import pandas as pd
import timm
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter

from astrolabe.driveside import DriveSide, held_out_countries, left_logit, load_manifest, split, to_input, weights
from astrolabe.pins import MODELS
from astrolabe.trainset import BIG


def auc(y: np.ndarray, s: np.ndarray) -> float:
    r = pd.Series(s).rank().to_numpy()
    n1 = y.sum()
    n0 = len(y) - n1
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


@torch.no_grad()
def evaluate(model, loader, df: pd.DataFrame, device) -> dict:
    model.eval()
    out = []
    for x, _ in loader:
        with torch.autocast(device, dtype=torch.bfloat16):
            out.append(left_logit(model, to_input(x, device)).float().cpu())
    s = torch.cat(out).numpy()
    y = df["drives_left"].to_numpy(int)
    ok = pd.Series((s > 0) == (y == 1), index=df.index)
    by = ok.groupby(df["country"]).mean()
    big = df["country"].value_counts()
    by = by[big[by.index] >= 30]
    # Averaged over countries within each side, then over the sides: chance is 50%.
    sides = by.groupby(df.groupby("country")["drives_left"].first()[by.index]).mean()
    sure = np.abs(s) >= np.quantile(np.abs(s), 0.75)
    return {"accuracy": float(sides.mean()), "accuracy_left": float(sides.get(True, np.nan)),
            "accuracy_right": float(sides.get(False, np.nan)), "auc": auc(y, s),
            "accuracy_surest_quarter": float(ok[sure].mean()),
            "loss": float(F.binary_cross_entropy_with_logits(torch.tensor(s), torch.tensor(y).float())),
            "by_country": by.round(3).to_dict()}


@hydra.main(version_base=None, config_path="../conf", config_name="drive_side")
def main(cfg: DictConfig) -> None:
    torch.manual_seed(cfg.seed)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run = BIG / "runs" / cfg.name
    run.mkdir(parents=True, exist_ok=True)

    df = load_manifest(BIG / "manifest", cfg.shards)
    part = split(df, held_out_countries(df, cfg), cfg.val_share)
    train = df[part == "train"].reset_index(drop=True)
    evals = {}
    for k in ("val", "held_out"):
        d = df[part == k]
        evals[k] = d.sample(min(cfg.val_max, len(d)), random_state=0).reset_index(drop=True)
    print(f"train {len(train):,} photos, {train['country'].nunique()} countries, {train['drives_left'].mean():.0%} left; "
          + "; ".join(f"{k} {len(d):,}" for k, d in evals.items()), flush=True)

    root = BIG / "train320"
    mk = lambda d, t: DriveSide(d, root, cfg.height, cfg.width, t, cfg.mirror)
    opts = dict(num_workers=cfg.workers, pin_memory=device == "cuda")
    eval_loaders = {k: DataLoader(mk(d, False), batch_size=cfg.batch, **opts) for k, d in evals.items()}

    hub = f"timm/{cfg.model}"
    model = timm.create_model(cfg.model, pretrained=True, num_classes=1, drop_path_rate=0.1,
                              pretrained_cfg_overlay={"hf_hub_id": f"{hub}@{MODELS[hub]}"})
    model = model.to(device, memory_format=torch.channels_last)
    head = [p for n, p in model.named_parameters() if n.startswith("head")]
    body = [p for n, p in model.named_parameters() if not n.startswith("head")]
    opt = torch.optim.AdamW([{"params": body, "lr": cfg.backbone_lr}, {"params": head, "lr": cfg.lr}],
                            weight_decay=cfg.weight_decay, fused=device == "cuda")
    steps = cfg.samples_per_epoch // cfg.batch
    total = cfg.max_steps or steps * cfg.epochs
    warm = max(1, int(cfg.warmup * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min((i + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(1, max(0, i - warm) / max(1, total - warm))))))

    first, history, last = 0, [], run / "last.pt"
    if last.exists() and not cfg.max_steps:
        ck = torch.load(last, map_location="cpu", weights_only=True)
        if ck["cfg"] != OmegaConf.to_yaml(cfg):
            raise SystemExit(f"{last} was made with other settings; use a new name=")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        first, history = ck["epoch"] + 1, json.loads(ck["history"])
        print(f"resuming at epoch {first}")
    net = torch.compile(model) if cfg.compile else model
    tb = SummaryWriter(run / "tb")
    step = first * steps

    for epoch in range(first, cfg.epochs):
        g = torch.Generator().manual_seed(cfg.seed * 1000 + epoch)
        sampler = WeightedRandomSampler(torch.tensor(weights(train)), steps * cfg.batch, generator=g)
        loader = DataLoader(mk(train, True), batch_size=cfg.batch, sampler=sampler, drop_last=True, generator=g, **opts)
        model.train()
        seen, t = torch.zeros(2, device=device), time.time()
        for i, (x, y) in enumerate(loader, 1):
            y = y.to(device, non_blocking=True)
            with torch.autocast(device, dtype=torch.bfloat16):
                logit = net(to_input(x, device)).squeeze(1)
            loss = F.binary_cross_entropy_with_logits(logit.float(), y * (1 - cfg.smoothing) + cfg.smoothing / 2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            seen += torch.stack([loss.detach(), ((logit > 0) == (y > 0.5)).float().mean()])
            if i % 50 == 0:
                mean_loss, a = (seen / 50).tolist()
                if not math.isfinite(mean_loss):
                    raise SystemExit("loss is not finite")
                rate = 50 * cfg.batch / (time.time() - t)
                tb.add_scalar("train/loss", mean_loss, step)
                tb.add_scalar("train/accuracy", a, step)
                tb.add_scalar("train/photos_per_second", rate, step)
                if i % 250 == 0 or cfg.max_steps:
                    print(f"epoch {epoch} step {i}/{steps} loss {mean_loss:.3f} acc {a:.3f} {rate:.0f} photos/s "
                          f"{torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
                seen.zero_()
                t = time.time()
            if cfg.max_steps and step >= cfg.max_steps:
                break
        row = {"epoch": epoch}
        for k, d in evals.items():
            row[k] = evaluate(model, eval_loaders[k], d, device)
            for m, v in row[k].items():
                if m != "by_country":
                    tb.add_scalar(f"{k}/{m}", v, step)
            print(epoch, k, json.dumps(row[k]), flush=True)
        history.append(row)
        if cfg.max_steps:
            return
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": epoch,
                    "history": json.dumps(history), "cfg": OmegaConf.to_yaml(cfg)}, last.with_suffix(".tmp"))
        last.with_suffix(".tmp").replace(last)
        (run / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    tb.close()


if __name__ == "__main__":
    main()
