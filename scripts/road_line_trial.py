"""Can a ready-made model read the colour of painted road lines well enough to build a clue on?

The question, the three readers and the bar were written in docs/experiments.md
before any photo was looked at. The photos are picked as in object_trial.py and
none was in that trial. Each is labelled by eye first, in eval/road_line_trial.csv:
the centre (or lane) lines and the edge lines as y (yellow), w (white), b (both),
n (none to see) or u (unclear). `read` refuses to run until every photo has a label.

Usage, in order:
  uv run python scripts/road_line_trial.py look    photos to label, data/road_line_trial/ (local only)
  uv run python scripts/road_line_trial.py read    what the three readers say, results/road_line_answers.csv
  uv run python scripts/road_line_trial.py score   results/road_line_trial.json

SigLIP 2 was chosen and missed the bar on yellow. "Asked" looked good on all 200
photos, but that was seen afterwards, so --confirm runs the steps again on 200
new photos with that reader and its two certainties fixed first.
"""

import argparse
import colorsys
import json

import numpy as np
import pandas as pd
from object_trial import BAR_RIGHT, BAR_SHARE, pick, wilson
from PIL import Image, ImageDraw

from astrolabe.datasets import ROOT
from astrolabe.faces import blur_faces

LOCAL = ROOT / "data" / "road_line_trial"
LABELS = ROOT / "eval" / "road_line_trial.csv"
ANSWERS = ROOT / "results" / "road_line_answers.csv"
COLOURS = ("yellow", "white")
READERS = ("asked", "measured", "siglip")
SIGLIP = "google/siglip2-large-patch16-512"
SAYS = {"yellow": ["a road with a yellow line painted on it", "a road with yellow centre lines"],
        "white": ["a road with a white line painted on it", "a road with white lane markings"],
        None: ["a paved road with no painted lines", "a dirt road", "a photo with no road in it"]}
N, SEED = 200, 12
CONFIRM = {"reader": "asked", "certainty": {"yellow": 0.50, "white": 0.35}}


def confirm_files() -> None:
    global LOCAL, LABELS, ANSWERS
    LOCAL = ROOT / "data" / "road_line_confirm"
    LABELS = ROOT / "eval" / "road_line_confirm.csv"
    ANSWERS = ROOT / "results" / "road_line_confirm_answers.csv"


def look(confirm: bool) -> None:
    if LABELS.exists():
        raise SystemExit(f"{LABELS} exists; it may hold labels. Move it away first.")
    used = pd.concat([pd.read_csv(ROOT / "eval" / f"object_trial{k}_photos.csv", dtype={"id": str}) for k in ("", "_confirm")])
    if confirm:
        used = pd.concat([used, pd.read_csv(ROOT / "eval" / "road_line_trial.csv", dtype={"id": str})])
    p = pick(N + len(used) + 200, SEED)
    p = p[~p["id"].isin(used["id"])].head(N).reset_index(drop=True)
    p["half"] = "confirm" if confirm else np.where(p.index < N // 2, "choose", "check")
    (LOCAL / "photos").mkdir(parents=True, exist_ok=True)
    for r in p.itertuples():
        blur_faces(Image.open(r.path).convert("RGB"))[0].save(LOCAL / "photos" / f"{r.id}.jpg", quality=95)
    w, h = 510, 345
    for s in range(0, N, 9):
        sheet = Image.new("RGB", (3 * w, 3 * (h + 14)), "white")
        for j, r in enumerate(p.iloc[s:s + 9].itertuples()):
            im = Image.open(LOCAL / "photos" / f"{r.id}.jpg")
            im = im.crop((0, round(0.3 * im.height), im.width, im.height))  # upside-down photos are looked at again whole
            im.thumbnail((w - 6, h))
            sheet.paste(im, (j % 3 * w, j // 3 * (h + 14) + 14))
            ImageDraw.Draw(sheet).text((j % 3 * w + 4, j // 3 * (h + 14) + 1), f"#{r.Index}", fill="black")
        sheet.save(LOCAL / f"look_{s // 9:02d}.png")
    p[["id", "country", "half"]].assign(centre="", edge="").to_csv(LABELS, index_label="n", lineterminator="\n")


def labels() -> pd.DataFrame:
    df = pd.read_csv(LABELS, dtype={"id": str}, keep_default_na=False)
    if not (df["centre"].isin(list("ywbnu")) & df["edge"].isin(list("ywbnu"))).all():
        raise SystemExit("some photos have no label yet")
    for c in COLOURS:
        df[c] = df["centre"].isin([c[0], "b"]) | df["edge"].isin([c[0], "b"])
    return df


def paint_colour(im: Image.Image, box: tuple) -> tuple[float, float]:
    """How yellow and how white the paint in a box is: the share of its brightest tenth that has each colour."""
    x0, y0, x1, y1 = (round(max(0, v)) for v in box)
    a = np.asarray(im)[y0:y1, x0:x1].reshape(-1, 3) / 255
    if len(a) < 20:
        return 0.0, 0.0
    a = a[a.max(1) >= np.quantile(a.max(1), 0.9)]
    h, s, _ = np.array([colorsys.rgb_to_hsv(*p) for p in a[:: max(1, len(a) // 400)]]).T
    yellow = (h > 0.07) & (h < 0.19) & (s > 0.25)
    return float(yellow.mean()), float((s < 0.18).mean())


def ask_siglip(ims: list, out: dict) -> None:
    import torch
    from transformers import AutoModel, AutoProcessor

    from astrolabe.pins import MODELS

    proc = AutoProcessor.from_pretrained(SIGLIP, revision=MODELS[SIGLIP])
    model = AutoModel.from_pretrained(SIGLIP, revision=MODELS[SIGLIP], dtype=torch.float16).to("cuda").eval()
    texts = [t for v in SAYS.values() for t in v]
    kind = np.array([c or "none" for c, v in SAYS.items() for _ in v])
    for k, im in enumerate(ims):
        im = im.crop((0, round(0.3 * im.height), im.width, im.height))
        x = proc(images=im, text=texts, padding="max_length", max_length=64, return_tensors="pt").to("cuda")
        x["pixel_values"] = x["pixel_values"].half()
        with torch.no_grad():
            p = model(**x).logits_per_image[0].float().softmax(0).cpu().numpy()
        for c in COLOURS:
            out[f"siglip_{c}"][k] = p[kind == c].sum()


def read(confirm: bool) -> None:
    from astrolabe.detect import Detector

    df = labels()  # stops here if the photos aren't labelled
    ims = [Image.open(LOCAL / "photos" / f"{i}.jpg").convert("RGB") for i in df["id"]]
    out = {f"{r}_{c}": np.zeros(len(df)) for r in (READERS if not confirm else ("asked",)) for c in COLOURS}
    det = Detector(["yellow road line", "white road line", "road", "kerb"])
    any_line = None if confirm else Detector(["painted road line", "road", "kerb"])
    for k, im in enumerate(ims):
        for phrase, sure, *_ in det(im, 0.1):
            for c in COLOURS:
                if phrase.startswith(c):
                    out[f"asked_{c}"][k] = max(out[f"asked_{c}"][k], sure)
        for phrase, sure, *box in any_line(im, 0.1) if any_line else ():
            if phrase == "painted road line":
                for c, share in zip(COLOURS, paint_colour(im, box)):
                    out[f"measured_{c}"][k] = max(out[f"measured_{c}"][k], sure * share)
    if not confirm:
        ask_siglip(ims, out)
    df[["n", "id"]].assign(**{k: v.round(4) for k, v in out.items()}).to_csv(ANSWERS, index=False, lineterminator="\n")


def rates(d: pd.DataFrame, reader: str, cut: dict) -> dict:
    out, good = {}, np.zeros(len(d), bool)
    for c in COLOURS:
        said = d[f"{reader}_{c}"] >= cut[c]
        k, n = int((said & d[c]).sum()), int(said.sum())
        good |= (said & d[c]).to_numpy()
        out[c] = {"photos_with_it": int(d[c].sum()), "said": n, "right": k / max(n, 1), "right_range": wilson(k, n)}
    out["share_of_photos"] = float(good.mean())
    out["share_range"] = wilson(int(good.sum()), len(d))
    out["passes"] = all(out[c]["right"] >= BAR_RIGHT for c in COLOURS) and out["share_of_photos"] >= BAR_SHARE
    return out


def score(confirm: bool) -> None:
    f = ROOT / "results" / "road_line_trial.json"
    df = labels().merge(pd.read_csv(ANSWERS, dtype={"id": str}), on=["n", "id"], validate="1:1")
    if confirm:
        out = json.loads(f.read_text(encoding="utf-8"))
        out["confirm"] = CONFIRM | rates(df, CONFIRM["reader"], CONFIRM["certainty"])
        f.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(out["confirm"], indent=2))
        return
    a, b = df[df["half"] == "choose"], df[df["half"] == "check"]
    out = {"bar": {"right": BAR_RIGHT, "share_of_photos": BAR_SHARE}, "choose": {}}
    for r in READERS:
        cut = {}
        for c in COLOURS:  # the lowest certainty at which 80% of the answers at or above it are right
            t = [v for v in np.unique(a[f"{r}_{c}"]) if v > 0 and a[a[f"{r}_{c}"] >= v][c].mean() >= BAR_RIGHT]
            cut[c] = float(t[0]) if t else 9.0  # 9: it never says this colour
        out["choose"][r] = {"certainty": cut} | rates(a, r, cut)
    best = max(READERS, key=lambda r: (out["choose"][r]["passes"], out["choose"][r]["share_of_photos"]))
    out["chosen"] = best
    out["check"] = rates(b, best, out["choose"][best]["certainty"])
    f.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["look", "read", "score"])
    ap.add_argument("--confirm", action="store_true")
    a = ap.parse_args()
    if a.confirm:
        confirm_files()
    {"look": look, "read": read, "score": score}[a.step](a.confirm)
