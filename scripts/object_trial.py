"""Can a ready-made detector find roadside objects well enough to build clues on?

Grounding DINO (Apache-2.0) finds things from a text description. The trial
asks for utility poles, bollards or roadside marker posts, and traffic signs
in 200 road photos, and every box is then judged by eye.

The bar, set before any box was looked at (docs/experiments.md): about 80% of
an object's boxes are right, and it shows up in at least 15% of photos. The
certainty a box needs is chosen on 100 of the photos and checked on the other
100, so the choice can't flatter the result.

The photos are OSV-5M test photos that are in none of our test sets and share
no drive with them, one per country in turn. Faces are blurred first.

Usage, in order:
  uv run python scripts/object_trial.py find      eval/object_trial_boxes.csv
  uv run python scripts/object_trial.py sheets    numbered crops to judge, data/object_trial/ (local only)
  uv run python scripts/object_trial.py score     after filling in the `right` column (1 or 0)

Poles missed the bar with the certainty chosen that way, but a higher one looked
good on both halves. As that was seen afterwards, --confirm runs all three steps
again on 150 new photos, for poles only, with the certainty fixed at 0.35 first.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from astrolabe.datasets import ROOT, SEALED
from astrolabe.faces import blur_faces

OSV = ROOT / "data" / "osv5m"
LOCAL = ROOT / "data" / "object_trial"
BOXES = ROOT / "eval" / "object_trial_boxes.csv"
CONFIRM_BOXES = ROOT / "eval" / "object_trial_confirm_boxes.csv"
MODEL = "IDEA-Research/grounding-dino-base"
# What the detector is asked for, and what we count it as. None: a lookalike, asked for so it has its own name.
ASK = {"utility pole": "pole", "street light": None, "tree trunk": None, "fence post": None,
       "bollard": "bollard", "roadside marker post": "bollard", "traffic sign": "sign", "billboard": None}
LOWEST = 0.25  # boxes below this certainty are never looked at
CONFIRM = {"object": "pole", "certainty": 0.35, "photos": 150}
SEED = 11
BAR_RIGHT, BAR_SHARE = 0.80, 0.15


def wilson(k: int, n: int) -> list[float]:
    """The 95% range of a share, k out of n."""
    if not n:
        return [0.0, 1.0]
    p, z = k / n, 1.96
    mid, half = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [(mid - half) / (1 + z * z / n), (mid + half) / (1 + z * z / n)]


def pick(n: int, seed: int) -> pd.DataFrame:
    """n photos outside every test set, one per drive, country by country in rounds, at most 2 per photographer."""
    have = {p.stem: p for p in (OSV / "images" / "test").rglob("*.jpg")}
    df = pd.read_csv(OSV / "test.csv", dtype={"id": str}, keep_default_na=False,
                     usecols=["id", "country", "sequence", "creator_username"])
    df = df[df["id"].isin(have) & (df["country"] != "") & (df["sequence"] != "")]
    lists = [ROOT / "eval" / "osv5m_sample_2000.csv", SEALED["sealed_road"].sample, SEALED["sealed_unseen"].sample]
    used = pd.concat([pd.read_csv(f, dtype={"id": str}, keep_default_na=False) for f in lists])
    df = df[~df["id"].isin(used["id"]) & ~df["sequence"].isin(used["sequence"])]
    df = df.sample(frac=1, random_state=seed).drop_duplicates("sequence").groupby("creator_username").head(2)
    df = df.assign(turn=df.groupby("country").cumcount()).sort_values("turn", kind="stable").head(n)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    return df.assign(half=np.where(df.index < n // 2, "choose", "check"), path=[str(have[i]) for i in df["id"]])


def find(photos: pd.DataFrame, boxes: Path, only: str | None = None, lowest: float = LOWEST) -> None:
    import torch
    from torchvision.ops import nms
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    from astrolabe.pins import MODELS

    if boxes.exists():
        raise SystemExit(f"{boxes} exists; it may hold judgements. Move it away first.")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoProcessor.from_pretrained(MODEL, revision=MODELS[MODEL])
    model = AutoModelForZeroShotObjectDetection.from_pretrained(MODEL, revision=MODELS[MODEL]).to(dev).eval()
    prompt = " . ".join(ASK) + " ."
    (LOCAL / "photos").mkdir(parents=True, exist_ok=True)
    rows = []
    for r in photos.itertuples():
        im = blur_faces(Image.open(r.path).convert("RGB"))[0]
        im.save(LOCAL / "photos" / f"{r.id}.jpg", quality=92)
        x = proc(images=im, text=prompt, return_tensors="pt").to(dev)
        with torch.no_grad():
            out = model(**x)
        # Each phrase is a run of tokens between full stops; a box's score for a phrase is its best token.
        toks = proc.tokenizer.convert_ids_to_tokens(x["input_ids"][0])
        spans, cur = [], []
        for j, t in enumerate(toks):
            if t == ".":
                spans.append(cur)
                cur = []
            elif t not in ("[CLS]", "[SEP]"):
                cur.append(j)
        assert len(spans) == len(ASK), spans
        p = out.logits[0].sigmoid()
        s = torch.stack([p[:, k].max(1).values for k in spans], 1)
        score, what = s.max(1)
        c = out.pred_boxes[0] * torch.tensor([im.width, im.height] * 2, device=dev)
        box = torch.cat([c[:, :2] - c[:, 2:] / 2, c[:, :2] + c[:, 2:] / 2], 1)
        ok = score >= lowest
        score, what, box = score[ok], what[ok], box[ok]
        for k in nms(box.float(), score.float(), 0.5).tolist():
            phrase = list(ASK)[what[k]]
            if ASK[phrase] and only in (None, ASK[phrase]):
                rows.append([r.id, r.country, r.half, ASK[phrase], phrase, round(score[k].item(), 3),
                             *(round(v, 1) for v in box[k].tolist()), ""])
    df = pd.DataFrame(rows, columns=["photo", "country", "half", "object", "asked", "score", "x0", "y0", "x1", "y1", "right"])
    df = df.sort_values(["object", "half", "score"], ascending=[True, False, False]).reset_index(drop=True)
    df.insert(0, "box", df.index)
    df.to_csv(boxes, index=False, lineterminator="\n")
    photos[["id", "country", "half", "creator_username"]].to_csv(boxes.with_name(boxes.name.replace("boxes", "photos")),
                                                                 index=False, lineterminator="\n")
    print(df.groupby(["object", "half"])["score"].describe()[["count", "50%"]])


def sheets(boxes: Path, per_row: int = 8, rows: int = 5, size: int = 240) -> None:
    df = pd.read_csv(boxes, dtype={"photo": str}, keep_default_na=False)
    for obj, g in df.groupby("object"):
        for s in range(math.ceil(len(g) / (per_row * rows))):
            sheet = Image.new("RGB", (per_row * size, rows * (size + 18)), "white")
            d = ImageDraw.Draw(sheet)
            for j, b in enumerate(g.iloc[s * per_row * rows:(s + 1) * per_row * rows].itertuples()):
                im = Image.open(LOCAL / "photos" / f"{b.photo}.jpg").convert("RGB")
                side = min(max(1.5 * max(b.x1 - b.x0, b.y1 - b.y0), 110), max(im.size))
                cx, cy = (b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2
                q = (cx - side / 2, cy - side / 2, cx + side / 2, cy + side / 2)
                crop = im.crop(tuple(map(round, q))).resize((size - 4, size - 4), Image.LANCZOS)
                k = (size - 4) / side
                ImageDraw.Draw(crop).rectangle([(b.x0 - q[0]) * k - 2, (b.y0 - q[1]) * k - 2, (b.x1 - q[0]) * k + 2,
                                                (b.y1 - q[1]) * k + 2], outline=(255, 0, 0), width=2)
                x, y = j % per_row * size, j // per_row * (size + 18)
                sheet.paste(crop, (x + 2, y + 16))
                d.text((x + 4, y + 2), f"#{b.box}", fill="black")
            sheet.save(LOCAL / f"{boxes.stem}_{obj}_{s:02d}.png")
    print(f"sheets in {LOCAL}")


def judged(boxes: Path) -> pd.DataFrame:
    df = pd.read_csv(boxes, dtype={"photo": str}, keep_default_na=False)
    if (df["right"] == "").any():
        raise SystemExit(f"{(df['right'] == '').sum()} boxes are not judged yet")
    return df.assign(right=df["right"].astype(int))


def rate(hit: pd.DataFrame, photos: int) -> dict:
    """The two numbers of the bar for these boxes, with their ranges."""
    k, seen = int(hit["right"].sum()), hit[hit["right"] == 1]["photo"].nunique()
    r = {"photos": photos, "boxes": len(hit), "right": k / max(len(hit), 1), "right_range": wilson(k, len(hit)),
         "share_of_photos": seen / photos, "share_range": wilson(seen, photos)}
    return r | {"passes": r["right"] >= BAR_RIGHT and r["share_of_photos"] >= BAR_SHARE}


def score(confirm: bool) -> None:
    f = ROOT / "results" / "object_trial.json"
    if confirm:
        out = json.loads(f.read_text(encoding="utf-8"))
        out["confirm"] = CONFIRM | rate(judged(CONFIRM_BOXES), CONFIRM["photos"])
        f.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(out["confirm"], indent=2))
        return
    df = judged(BOXES)
    n = pd.read_csv(ROOT / "eval" / "object_trial_photos.csv")["half"].value_counts()
    out = {"model": MODEL, "bar": {"right": BAR_RIGHT, "share_of_photos": BAR_SHARE}, "objects": {}}
    for obj, g in df.groupby("object"):
        a, b = g[g["half"] == "choose"], g[g["half"] == "check"]
        # The lowest certainty at which at least 80% of the boxes at or above it were right.
        fits = [t for t in sorted(a["score"].unique()) if a[a["score"] >= t]["right"].mean() >= BAR_RIGHT]
        r = {"all_boxes_right": float(b["right"].mean()), "certainty_needed": fits[0] if fits else None}
        r |= rate(b[b["score"] >= fits[0]], int(n["check"])) if fits else {"passes": False}
        out["objects"][obj] = r
    f.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["find", "sheets", "score"])
    ap.add_argument("--confirm", action="store_true")
    a = ap.parse_args()
    boxes = CONFIRM_BOXES if a.confirm else BOXES
    if a.step == "sheets":
        sheets(boxes)
    elif a.step == "score":
        score(a.confirm)
    elif a.confirm:
        first = pd.read_csv(ROOT / "eval" / "object_trial_photos.csv", dtype={"id": str})["id"]
        more = pick(200 + CONFIRM["photos"], SEED)
        find(more[~more["id"].isin(first)].assign(half="confirm"), boxes, CONFIRM["object"], CONFIRM["certainty"])
    else:
        find(pick(200, SEED), boxes)
