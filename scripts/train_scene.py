"""Train a network to read climate, land cover, soil and distance to the sea from a street photo.

One pretrained network with four answers, trained together. Settings live in
conf/scene.yaml. Checked after every pass on two sets: photos from map cells
kept out of training, and photos from countries it never saw. Only the second
shows whether it reads the landscape or recognises the country. The last pass
is kept; none is picked by its score. Safe to stop and restart.

Usage: uv run python scripts/train_scene.py [epochs=1 ...]
Curves: uv run tensorboard --logdir M:/astrolabe/runs
"""

import json
import math
import time

import hydra
import numpy as np
import timm
import torch
from omegaconf import DictConfig, OmegaConf
from torch.utils.data import DataLoader, WeightedRandomSampler
from torch.utils.tensorboard import SummaryWriter

from astrolabe.driveside import split, to_input
from astrolabe.pins import MODELS
from astrolabe.scene import KINDS, OUTPUTS, Scenes, country_weights, load_scenes, scene_loss, score, usable_codes
from astrolabe.trainset import BIG


@torch.no_grad()
def answers(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    out, ys = [], []
    for x, y in loader:
        with torch.autocast(device, dtype=torch.bfloat16):
            out.append(model(to_input(x, device)).float().cpu())
        ys.append(y)
    return torch.cat(out).numpy(), torch.cat(ys).numpy()


@hydra.main(version_base=None, config_path="../conf", config_name="scene")
def main(cfg: DictConfig) -> None:
    torch.manual_seed(cfg.seed)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    run = BIG / "runs" / cfg.name
    run.mkdir(parents=True, exist_ok=True)

    df = load_scenes(BIG / "manifest")
    part = split(df, list(cfg.held_out), cfg.val_share)
    train = df[part == "train"].reset_index(drop=True)
    usable = usable_codes(train, cfg.min_photos)
    common = {k: int(train[k][train[k].isin(usable[k])].mode()[0]) for k in KINDS}
    evals = {}
    for k in ("val", "held_out"):
        d = df[part == k]
        evals[k] = d.sample(min(cfg.val_max, len(d)), random_state=0).reset_index(drop=True)
    print(f"train {len(train):,} photos, {train['country'].nunique()} countries; kinds learned: "
          + ", ".join(f"{len(v)} {k}" for k, v in usable.items())
          + "; " + "; ".join(f"{k} {len(d):,}" for k, d in evals.items()), flush=True)

    opts = dict(num_workers=cfg.workers, pin_memory=device == "cuda")

    def photos(d, t):
        return Scenes(d, BIG / "train320", cfg.height, cfg.width, t, usable)

    eval_loaders = {k: DataLoader(photos(d, False), batch_size=cfg.batch, **opts) for k, d in evals.items()}
    hub = f"timm/{cfg.model}"
    model = timm.create_model(cfg.model, pretrained=True, num_classes=OUTPUTS, drop_path_rate=0.1,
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
        if ck["cfg"] != OmegaConf.to_yaml(cfg) or json.loads(ck["usable"]) != usable:
            raise SystemExit(f"{last} was made with other settings or photos; use a new name=")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        first, history = ck["epoch"] + 1, json.loads(ck["history"])
        print(f"resuming at epoch {first}")
    tb = SummaryWriter(run / "tb")
    step = first * steps

    for epoch in range(first, cfg.epochs):
        g = torch.Generator().manual_seed(cfg.seed * 1000 + epoch)
        sampler = WeightedRandomSampler(torch.tensor(country_weights(train)), steps * cfg.batch, generator=g)
        loader = DataLoader(photos(train, True), batch_size=cfg.batch, sampler=sampler, drop_last=True, generator=g, **opts)
        model.train()
        seen, t = torch.zeros(1, device=device), time.time()
        for i, (x, y) in enumerate(loader, 1):
            y = y.to(device, non_blocking=True)
            with torch.autocast(device, dtype=torch.bfloat16):
                out = model(to_input(x, device))
            loss = scene_loss(out, y, cfg.smoothing)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            seen += loss.detach()
            if i % 50 == 0:
                mean_loss = seen.item() / 50
                if not math.isfinite(mean_loss):
                    raise SystemExit("loss is not finite")
                tb.add_scalar("train/loss", mean_loss, step)
                if i % 250 == 0:
                    print(f"epoch {epoch} step {i}/{steps} loss {mean_loss:.3f} {50 * cfg.batch / (time.time() - t):.0f} photos/s",
                          flush=True)
                seen.zero_()
                t = time.time()
            if cfg.max_steps and step >= cfg.max_steps:
                break
        row = {"epoch": epoch}
        for k in evals:
            row[k] = score(*answers(model, eval_loaders[k], device), usable, common)
            for kind, r in row[k].items():
                for m, v in r.items():
                    tb.add_scalar(f"{k}/{kind}_{m}", v, step)
            print(epoch, k, json.dumps(row[k]), flush=True)
        history.append(row)
        if cfg.max_steps:
            return
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": epoch,
                    "history": json.dumps(history), "cfg": OmegaConf.to_yaml(cfg), "usable": json.dumps(usable)},
                   last.with_suffix(".tmp"))
        last.with_suffix(".tmp").replace(last)
        (run / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    tb.close()


if __name__ == "__main__":
    main()
