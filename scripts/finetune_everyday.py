"""Fine-tune the last blocks of an encoder on photos and their places, with a hand-written PyTorch loop.

Only small low-rank corrections (LoRA) and the head are trained; the head starts from a finished
run on frozen features, so the encoder isn't shaken by a random head. Settings are in
conf/everyday_finetune.yaml (Hydra), curves in TensorBoard under ASTROLABE_BIG/runs/everyday/<name>.

The card is shared, so a turn ends after `minutes` with exit code 3, and the next one resumes at
the last finished pass. Afterwards `embed_photos.py --encoder <name>` makes features with the new
encoder, and train_everyday.py judges them exactly like the frozen ones.

Usage: python scripts/gpu.py -- python scripts/finetune_everyday.py [key=value ...]
"""

import copy
import math
import os
import sys
import time

import hydra
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from train_everyday import Bank, Maps

from astrolabe.everyday import RUNS, Encoder, add_lora, lora_state, open_photo, rows_of, soft_targets, squash


def change(im: Image.Image, r: np.ndarray) -> Image.Image:
    """A random crop (at least 60% of the photo), light and colour. Never mirrored: writing and traffic have a side."""
    from PIL import ImageEnhance

    w, h = im.size
    area, shape = 0.6 + 0.4 * r[0], math.exp((r[1] - 0.5) * 0.5)
    cw, ch = min(w, round(w * math.sqrt(area * shape))), min(h, round(h * math.sqrt(area / shape)))
    left, top = round((w - cw) * r[2]), round((h - ch) * r[3])
    im = im.crop((left, top, left + cw, top + ch))
    for what, x in ((ImageEnhance.Brightness, r[4]), (ImageEnhance.Contrast, r[5]), (ImageEnhance.Color, r[6])):
        im = what(im).enhance(0.7 + 0.6 * x)
    return im.convert("L").convert("RGB") if r[7] < 0.05 else im


class Shots(Dataset):
    def __init__(self, files, size: int, train: bool):
        self.files, self.size, self.train = list(files), size, train

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, i: int):
        with open_photo(self.files[i]) as im:
            if self.train:
                im.draft("RGB", (self.size, self.size))
                im = change(im.convert("RGB"), torch.rand(8).numpy())  # torch's generator is reseeded per worker and pass
            return torch.from_numpy(squash(im, self.size).copy()), i


def features(enc: Encoder, x: torch.Tensor, layers) -> torch.Tensor:
    """The same vectors as the frozen run used, but with gradients."""
    tokens = enc.net.forward_features(enc.prepare(x))
    v = {0: enc.net.forward_head(tokens, pre_logits=True), 1: tokens[:, enc.net.num_prefix_tokens:].mean(1)}
    return torch.cat([F.normalize(v[k].float(), dim=1) * math.sqrt(v[k].shape[1]) for k in layers], 1)


def swap(params, shadow) -> None:
    for p, q in zip(params, shadow):
        p.data, q.data = q.data, p.data


@torch.no_grad()
def check(enc, head, m: Maps, d: pd.DataFrame, rows, settings, layers, cfg) -> dict:
    """Log score and right country of the head alone."""
    enc.eval()
    head.eval()
    out = []
    for x, _ in DataLoader(Shots(d["file"], enc.size, False), batch_size=32, num_workers=cfg.workers):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = features(enc, x, layers)
        out.append(head(f.float())[0].float())
    r = m.score((torch.cat(out), *[torch.zeros(len(d), 1, device="cuda")] * 2), {**settings, "mix": 1.0}, d, rows)
    return {"log_score": float(r["log_score"].mean()), "right": float(r["right"].mean()), "median_km": float(r["km"].median())}


@hydra.main(version_base=None, config_path="../conf", config_name="everyday_finetune")
def main(cfg: DictConfig) -> None:
    began = time.time()
    torch.set_float32_matmul_precision("high")
    folder = RUNS / cfg.name
    m, settings = Maps.load(RUNS / cfg.start / "model.pt")
    if len(m.cfg.encoders) != 1 or not set(m.cfg.layers) <= {0, 1}:
        raise SystemExit("the starting run must use one encoder and layers 0 and 1")
    layers, name = list(m.cfg.layers), m.cfg.encoders[0]
    df = Bank([name], layers[:1]).df
    rows = rows_of(df["latitude"], df["longitude"], m.grid.index)
    cls = m.class_of[rows]
    split = df["split"].to_numpy()
    tr = np.flatnonzero((split == "train") & (cls >= 0))
    if not m.head_countries:  # the numbers must mean the same countries as in the head we start from
        raise SystemExit(f"{cfg.start} was saved without its list of countries; train it again")
    codes = {c: k for k, c in enumerate(m.head_countries)}
    new = set(df["country"][split == "train"]) - set(codes)
    if new:
        raise SystemExit(f"{cfg.start} never saw {len(new)} of these countries; train it again on all the photos")
    country = torch.tensor(df["country"].map(codes).fillna(0).to_numpy(np.int64), device="cuda")
    cls_t = torch.tensor(np.maximum(cls, 0), device="cuda")
    soft = soft_targets(torch.load(RUNS / cfg.start / "model.pt", weights_only=True)["centres"].cpu().numpy(), cfg.soft_km).cuda()

    torch.manual_seed(cfg.seed)
    enc, head = Encoder(name), m.head
    lora = add_lora(enc.net, cfg.blocks, cfg.rank, cfg.scale, cfg.lora_drop)
    enc.net.set_grad_checkpointing(True)
    params = [*lora, *head.parameters()]
    shadow = copy.deepcopy([p.detach() for p in params])
    opt = torch.optim.AdamW([{"params": lora, "lr": cfg.lr}, {"params": list(head.parameters()), "lr": cfg.head_lr}],
                            weight_decay=cfg.weight_decay, fused=True)
    steps = cfg.photos_per_pass // (cfg.batch * cfg.accumulate)
    total, warm = steps * cfg.passes, max(1, int(cfg.warmup * steps * cfg.passes))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min((i + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(1, max(0, i - warm) / max(1, total - warm))))))
    print(f"{len(tr):,} training photos, {sum(p.numel() for p in lora):,} trained numbers in the encoder, {steps} steps a pass", flush=True)

    first, last, made_with = 0, folder / "last.pt", OmegaConf.to_yaml({k: v for k, v in cfg.items() if k not in ("minutes", "workers")})
    if last.exists() and not cfg.max_steps:
        ck = torch.load(last, map_location="cuda", weights_only=True)
        if ck["made_with"] != made_with:
            raise SystemExit(f"{last} was made with other settings; use another name")
        for p, a in zip(params, ck["params"]):
            p.data.copy_(a)
        for q, b in zip(shadow, ck["shadow"]):
            q.copy_(b)
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        first = ck["done"]
    kinds = df["kind"].to_numpy()
    target = cfg.target if (kinds == cfg.target).any() else "road"
    pick = lambda s: np.random.default_rng(0).permutation(np.flatnonzero((split == s) & (kinds == target)))[:cfg.val_photos]
    seen_train, val = pick("train"), pick("val")
    road = kinds[tr] == "road"
    share = road.mean() if cfg.road_share is None or road.all() or not road.any() else cfg.road_share
    w = np.where(road, share / max(road.sum(), 1), (1 - share) / max((~road).sum(), 1))
    tb = None if cfg.max_steps else SummaryWriter(folder / "tb")

    def report(k: int) -> None:
        swap(params, shadow)
        for part, i in (("val", val), ("train", seen_train)):
            r = check(enc, head, m, df.iloc[i], rows[i], settings, layers, cfg)
            print(f"after {k} passes, {part}: " + ", ".join(f"{a} {b:.3f}" for a, b in r.items()), flush=True)
            for a, b in r.items():
                tb.add_scalar(f"{part}/{a}", b, k)
        swap(params, shadow)

    if first == 0 and not cfg.max_steps:
        report(0)
    longest = 0.0
    for k in range(first, cfg.passes):
        t = time.time()
        if longest and t - began + 1.1 * longest > 60 * cfg.minutes:
            sys.exit(3)
        g = np.random.default_rng([cfg.seed, k])
        order = tr[g.choice(len(tr), size=steps * cfg.batch * cfg.accumulate, replace=len(tr) < cfg.photos_per_pass, p=w)]
        gen = torch.Generator().manual_seed(cfg.seed * 1000 + k)
        loader = DataLoader(Shots(df["file"].to_numpy()[order], enc.size, True), batch_size=cfg.batch, num_workers=cfg.workers,
                            pin_memory=True, generator=gen)
        enc.train()
        head.train()
        loss_sum = 0.0
        for i, (x, at) in enumerate(loader):
            at = torch.tensor(order[at.numpy()], device="cuda")
            with torch.autocast("cuda", dtype=torch.bfloat16):
                a, b = head(features(enc, x, layers))
            loss = -(soft[cls_t[at]] * F.log_softmax(a.float(), 1)).sum(1).mean()
            loss = loss + cfg.country_weight * F.cross_entropy(b.float(), country[at])
            (loss / cfg.accumulate).backward()
            loss_sum += loss.detach()
            if (i + 1) % cfg.accumulate == 0:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                n = k * steps + (i + 1) // cfg.accumulate
                with torch.no_grad():
                    torch._foreach_lerp_(shadow, [p.data for p in params], 1 - min(cfg.ema, (1 + n) / (10 + n)))
                if cfg.max_steps and n >= cfg.max_steps:
                    torch.cuda.synchronize()
                    print(f"loss {float(loss_sum) / (i + 1):.2f}, {(i + 1) * cfg.batch / (time.time() - t):.1f} photos/s, "
                          f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GB")
                    return
        mean = float(loss_sum) / len(loader)
        if not math.isfinite(mean):
            raise SystemExit("loss is not finite")
        tb.add_scalar("train/loss", mean, k + 1)
        print(f"pass {k + 1}: loss {mean:.3f}, {len(order) / (time.time() - t):.1f} photos/s", flush=True)
        report(k + 1)
        torch.save({"params": [p.detach() for p in params], "shadow": shadow, "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "done": k + 1, "made_with": made_with}, last.with_suffix(".tmp"))
        os.replace(last.with_suffix(".tmp"), last)
        longest = max(longest, time.time() - t)
    tb.close()
    swap(params, shadow)
    torch.save({"lora": lora_state(enc.net), "encoder": name, "blocks": cfg.blocks, "rank": cfg.rank, "scale": cfg.scale,
                "cfg": OmegaConf.to_yaml(cfg)}, folder / "lora.pt")


if __name__ == "__main__":
    main()
