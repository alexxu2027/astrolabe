"""What in one photo moved the answer? The evidence maps behind the animated explainer.

- Cover test: a square is hidden at each place in turn, and every model, the road-photo switch, the weights and the
  confidence curve run again. The change in the answer is what that part of the photo was worth. It is done with a grey
  square and with a blurred one: what only one of them shows comes from the cover, not from the photo.
- Jitter: PLONK draws at random, so the uncovered photo is also run with other random numbers. A change
  smaller than that means nothing. Four times the published 256 draws are used here to keep it small; `sure_256`
  says how much the published setting moves by chance.
- Driving side: Grad-CAM of the one model that never trained on the photo's country, as in the published scores.
- Patches: DINOv2's patch features, their three strongest directions as colours. They show what the encoder finds
  alike, not why a country was chosen.

Writes data/blurred/evidence/<id>.npz and .json (local only).

Usage: uv run python scripts/gpu.py -- python scripts/evidence.py --id 1457788294571509
"""

import argparse
import gc
import json
import time

import cv2
import numpy as np
import pandas as pd
import torch

from astrolabe.borders import Borders
from astrolabe.calibrate import corrected
from astrolabe.countries import CountryLookup
from astrolabe.datasets import BLURRED, CANDIDATES, ROOT, Photos, get
from astrolabe.driveside import country_folds, grad_cam, left_logit, load_fold_models, load_manifest, prepare, to_input
from astrolabe.fusion import CountryTable, FusionModel, fuse, stack, zero_shot_feature
from astrolabe.hexmap import Base
from astrolabe.sources import EVERYDAY_PROMPTS, MAP_SOURCES, ROAD_PROMPTS, side_clue, source_maps, streetclip_clue
from astrolabe.trainset import BIG

DEV = "cuda" if torch.cuda.is_available() else "cpu"
OUT = BLURRED / "evidence"


def free() -> None:
    gc.collect()
    if DEV == "cuda":
        torch.cuda.empty_cache()


def covers(im, side: int, across: int, down: int):
    """(boxes, photos): the photo with one square hidden at a time, first all grey ones, then all blurred ones."""
    from PIL import Image

    a = np.asarray(im)
    h, w = a.shape[:2]
    boxes = [(int(x), int(y), side, side) for y in np.linspace(0, h - side, down).round() for x in np.linspace(0, w - side, across).round()]
    grey = np.broadcast_to(a.reshape(-1, 3).mean(0).round().astype(np.uint8), a.shape)
    soft = cv2.GaussianBlur(a, (0, 0), side / 3)
    out = []
    for fill in (grey, soft):
        for x, y, bw, bh in boxes:
            b = a.copy()
            b[y:y + bh, x:x + bw] = fill[y:y + bh, x:x + bw]
            out.append(Image.fromarray(b))
    return boxes, out


def plonk(checkpoint: str, photos: list, seeds: list[int], draws: int):
    """Candidates per photo. Each photo starts from its own seed, so equal seeds mean equal random numbers."""
    from astrolabe.priors.plonk_prior import PlonkPrior

    p, out = PlonkPrior(checkpoint=checkpoint, n_samples=draws), []
    for im, s in zip(photos, seeds, strict=True):
        p.generator.manual_seed(s)
        o = p.predict([im])[0]
        out.append((o.lats, o.lons, np.full(len(o.lats), 1 / len(o.lats))))
    return p, out


def patches(im, long_side: int = 1456) -> np.ndarray:
    """(rows, columns, 3) in 0..1: the three strongest directions of DINOv2's patch features."""
    from PIL import Image

    from astrolabe.encoders import _IMAGENET_MEAN, _IMAGENET_STD, DinoV2Encoder

    s = long_side / max(im.size)
    w, h = (round(d * s / 14) * 14 for d in im.size)
    x = (np.asarray(im.resize((w, h), Image.BICUBIC), np.float32) / 255 - _IMAGENET_MEAN) / _IMAGENET_STD
    m = DinoV2Encoder.shared().model
    with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
        t = m(pixel_values=torch.from_numpy(x.transpose(2, 0, 1))[None].to(DEV)).last_hidden_state[0]
    t = t[1 + m.config.num_register_tokens:].float()
    t = t - t.mean(0)
    v = torch.linalg.svd(t, full_matrices=False)[2][:3]
    c = (t @ v.T).cpu().numpy()
    lo, hi = np.quantile(c, [0.02, 0.98], axis=0)
    return np.clip((c - lo) / (hi - lo), 0, 1).reshape(h // 14, w // 14, 3)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--id", required=True)
    ap.add_argument("--side", type=int, default=96, help="size of the hidden square, in pixels")
    ap.add_argument("--across", type=int, default=18)
    ap.add_argument("--down", type=int, default=10)
    ap.add_argument("--jitter", type=int, default=12, help="extra runs of the uncovered photo")
    ap.add_argument("--draws", type=int, default=1024, help="PLONK's draws per run; a multiple of 256")
    a = ap.parse_args()
    ds = get("osv5m")
    sample = pd.read_csv(ds.sample, dtype={"id": str}, keep_default_na=False)
    row = sample.set_index("id").loc[a.id]
    im = Photos(ds).open(a.id, row["path"]).convert("RGB")
    from astrolabe.sources import load_text_clues
    if any(load_text_clues("osv5m", [a.id], Borders())[0].values()):
        raise SystemExit("text was read in this photo, and the cover test doesn't run the text reader; pick another photo")
    boxes, hidden = covers(im, a.side, a.across, a.down)
    photos = [im] * (1 + a.jitter) + hidden  # 0: the photo; then the same with other random numbers; then the covers
    seeds = list(range(1 + a.jitter)) + [0] * len(hidden)
    n, t0 = len(photos), time.time()
    print(f"{im.size}, {len(boxes)} places, {n} runs", flush=True)

    # --- every source on every version of the photo
    cands = {}
    from astrolabe.priors.streetclip_prior import StreetCLIPPrior
    sc = StreetCLIPPrior(CountryLookup(ROOT / "data" / "osv5m" / "test.csv", exclude_ids=sample["id"]))
    emb = np.concatenate([sc.encoder.encode(photos[i:i + 16])[1] for i in range(0, n, 16)])
    clues = [streetclip_clue(p, sc.codes) for p in sc.country_probs(emb)]
    text = sc.encoder.encode_text(ROAD_PROMPTS + EVERYDAY_PROMPTS)
    model = FusionModel.load(ROOT / "results" / "fusion_model.json")
    g = model.road_likeness(zero_shot_feature(emb, text[:len(ROAD_PROMPTS)], text[len(ROAD_PROMPTS):]))
    p, cands["plonk"] = plonk("osv5m", photos, seeds, a.draws)
    print(f"StreetCLIP and PLONK (road) {time.time() - t0:.0f} s", flush=True)
    from astrolabe.encoders import StreetCLIPEncoder
    StreetCLIPEncoder._shared = sc = p = None
    free()
    p, cands["plonk_yfcc"] = plonk("yfcc", photos, seeds, a.draws)
    colours = patches(im)
    print(f"PLONK (Flickr) and patches {time.time() - t0:.0f} s", flush=True)
    from astrolabe.encoders import DinoV2Encoder
    DinoV2Encoder._shared = p = None
    free()
    from astrolabe.priors.osv5m_baseline_prior import OSV5MBaselinePrior
    p = OSV5MBaselinePrior(top_k=200)
    cands["osv5m_baseline"] = [(o.lats, o.lons, o.weights) for i in range(0, n, 16) for o in p.predict(photos[i:i + 16])]
    p = None
    free()
    from astrolabe.priors.geoclip_prior import GeoCLIPPrior
    p = GeoCLIPPrior(top_k=1000)
    cands["geoclip"] = [(o.lats, o.lons, o.weights) for o in p.predict(photos)]
    p = None
    free()
    folds = country_folds(load_manifest(BIG / "manifest"), 5)
    skipped = [k for k, f in enumerate(folds) if row["country"] in f]
    if not skipped:
        raise SystemExit("no driving-side model skipped this country; pick another photo")
    models, cfg = load_fold_models(BIG / "runs", DEV)
    side = models[skipped[0]]
    x = torch.stack([prepare(q, cfg.height, cfg.width) for q in photos])
    with torch.no_grad(), torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
        logit = torch.cat([left_logit(side, to_input(x[i:i + 48], DEV)).float().cpu() for i in range(0, n, 48)]).numpy()
    cam = grad_cam(side, to_input(x[:1], DEV))[1][0].float().cpu().numpy()
    models = side = None
    free()
    print(f"all models {time.time() - t0:.0f} s", flush=True)

    # --- the combined map of every version
    cells = Borders().cells(model.raw["res"])
    base = Base(model.raw["res"], frozenset().union(*cells.values()), sea_share=model.raw["sea_share"])
    table, codes = CountryTable(cells), list(cells)
    curve = json.loads((ROOT / "results" / "confidence.json").read_text(encoding="utf-8"))["model"]
    warm = json.loads((ROOT / "results" / "drive_side_folds.json").read_text(encoding="utf-8"))["temperature"]

    def fused(c: dict, clue: dict, z: float, road: float):
        st = stack(source_maps(c, clue, {"drive_side": side_clue(z, warm, codes)}, model.settings, base, cells))
        w = model.weights_for(road)
        own = np.stack([table.probs(fuse(st, e)) for e in np.eye(len(model.sources))])
        return table.probs(fuse(st, w)), own, w

    everyone, own = [], []
    for i in range(n):
        q, o, w = fused({k: cands[k][i] for k in MAP_SOURCES}, clues[i], float(logit[i]), float(g[i]))
        everyone.append(q)
        own.append(o)
    everyone, own = np.stack(everyone), np.stack(own)
    saved = {}
    for k in MAP_SOURCES:
        with np.load(CANDIDATES / f"{k}.npz") as d:
            j = int(np.flatnonzero(d["ids"] == a.id)[0])
            saved[k] = (d["lats"][j], d["lons"][j], d["weights"][j])
    published = fused(saved, clues[0], float(logit[0]), float(g[0]))[0]

    # The published setting, many times over: the uncovered runs' draws dealt at random into hands of 256.
    rng, small = np.random.default_rng(0), []
    for i in range(1 + a.jitter):
        deal = {k: rng.permutation(a.draws).reshape(-1, 256) for k in ("plonk", "plonk_yfcc")}
        for h in range(a.draws // 256):
            c = {k: cands[k][i] for k in MAP_SOURCES}
            for k, d in deal.items():
                c[k] = tuple(v[d[h]] for v in c[k][:2]) + (np.full(256, 1 / 256),)
            small.append(fused(c, clues[i], float(logit[i]), float(g[i]))[0])
    small = np.stack(small)

    top = int(published.argmax())
    sure = lambda q, road: np.asarray(corrected(q[..., top], road, curve), float)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{a.id}.npz", boxes=np.array(boxes), countries=everyone.astype(np.float32), own=own.astype(np.float32),
                        codes=table.codes.astype(str), sources=np.array(model.sources), road_like=g, logit=logit, cam=cam,
                        patches=colours, sure=sure(everyone, g), jitter=a.jitter)
    info = {"id": a.id, "size": im.size, "answer": str(table.codes[top]), "true": row["country"], "credit": row["creator_username"],
            "sure_published": float(sure(published[None], g[:1])[0]),
            "sure_now": float(sure(everyone, g)[0]), "sure_jitter": sure(everyone, g)[1:1 + a.jitter].round(4).tolist(),
            "sure_256": sure(small, np.full(len(small), g[0])).round(4).tolist(),
            "first_256": [str(c) for c in table.codes[small.argmax(1)]],
            "logit": float(logit[0]), "road_like": float(g[0]), "seconds": round(time.time() - t0)}
    (OUT / f"{a.id}.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
