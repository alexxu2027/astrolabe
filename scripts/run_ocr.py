"""Read the text in every photo of a test set with EasyOCR (Apache 2.0), on the GPU.

EasyOCR finds text boxes once per photo, but each of its readers knows one
writing system. So every box is read by each reader below and the most
confident reading wins. Readers that fail to load are skipped (and listed).

Output: data/blurred/ocr/<dataset>.jsonl, one line per photo: {"id", "boxes": [{"text",
"conf", "reader", "w", "h"}]}. Local only (data/ is gitignored): on everyday
photos the text can include names and phone numbers, so it is never committed.
Resumable: photos already in the file are skipped.

Not covered by EasyOCR: Greek, Hebrew, Georgian, Armenian, Khmer, Lao, Myanmar,
Sinhala, Ethiopic; Tamil is left out because its downloadable model doesn't match
EasyOCR's code (a size mismatch on load). Text in those scripts is missed (or misread as another script).

Usage: uv run python scripts/run_ocr.py --dataset {osv5m,im2gps3k} [--limit N]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from astrolabe.datasets import DATASETS, SEALED

ROOT = Path(__file__).resolve().parents[1]
MAX_SIDE = 1600  # downscale big photos: text finding cost grows with pixels
MIN_SIDE = 800  # enlarge photos shorter than this (OSV-5M photos are 512 px tall)

READERS = {
    "latin": ["en", "fr", "de", "es", "pt", "it", "nl", "pl", "tr", "cs", "ro", "hu", "sv", "da", "no",
              "hr", "sk", "sl", "lt", "lv", "et", "id", "ms", "vi"],  # EasyOCR has no Finnish model
    "cyrillic": ["ru", "rs_cyrillic", "be", "bg", "uk", "mn", "en"],
    "arabic": ["ar", "fa", "ur", "en"],
    "devanagari": ["hi", "mr", "ne", "en"],
    "bengali": ["bn", "as", "en"],
    "thai": ["th", "en"],
    "ch_sim": ["ch_sim", "en"],
    "ch_tra": ["ch_tra", "en"],
    "japanese": ["ja", "en"],
    "korean": ["ko", "en"],
    "telugu": ["te", "en"],
    "kannada": ["kn", "en"],
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="osv5m", choices=[*DATASETS, *SEALED])
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--upscale", type=float, default=1.0,
                    help="enlarge photos shorter than MIN_SIDE by this factor (tried 2x on 150 road photos: 5x slower, no gain)")
    ap.add_argument("--tag", default="", help="suffix for the output file (for trials)")
    args = ap.parse_args()

    import easyocr

    from astrolabe.datasets import OCR as OUT
    from astrolabe.datasets import Photos, get
    ds = get(args.dataset)
    photos = Photos(ds)
    sample = pd.read_csv(ds.sample, dtype={"id": str})
    if args.limit:
        sample = sample.head(args.limit)
    OUT.mkdir(parents=True, exist_ok=True)
    out_f = OUT / f"{ds.name}{'_limit' + str(args.limit) if args.limit else ''}{args.tag}.jsonl"
    done = set()
    if out_f.exists():
        done = {json.loads(line)["id"] for line in out_f.read_text(encoding="utf-8").splitlines() if line.strip()}

    finder = easyocr.Reader(["en"], gpu=True, recognizer=False, verbose=False)
    readers, failed = {}, []
    for name, langs in READERS.items():
        try:
            readers[name] = easyocr.Reader(langs, gpu=True, detector=False, verbose=False)
        except Exception as e:  # noqa: BLE001 - a missing reader just narrows coverage
            failed.append(f"{name}: {e}")
    print(f"readers: {list(readers)}; failed: {failed}")

    t0, n_new, n_text = time.perf_counter(), 0, 0
    with out_f.open("a", encoding="utf-8") as fh:
        for pid, path in tqdm(list(zip(sample["id"], sample["path"])), desc=f"OCR {ds.name}"):
            if pid in done:
                continue
            im = photos.open(pid, path)
            if max(im.size) > MAX_SIDE:
                im.thumbnail((MAX_SIDE, MAX_SIDE))
            elif args.upscale > 1 and min(im.size) < MIN_SIDE:  # small photos: signs are a few pixels tall
                im = im.resize((int(im.width * args.upscale), int(im.height * args.upscale)), Image.LANCZOS)
            img = np.asarray(im)
            horiz, free = finder.detect(img)
            horiz, free = horiz[0], free[0]
            boxes = []
            if horiz or free:
                best: dict[str, dict] = {}  # keyed by the box's corners, the same for every reader
                for name, r in readers.items():
                    res = r.recognize(img, horizontal_list=horiz, free_list=free, detail=1, paragraph=False)
                    for box, text, conf in res:
                        i = json.dumps([[float(v) for v in pt] for pt in box])
                        if i not in best or conf > best[i]["conf"]:
                            xs, ys = [p[0] for p in box], [p[1] for p in box]
                            best[i] = {"text": text, "conf": float(conf), "reader": name,
                                       "w": float(max(xs) - min(xs)), "h": float(max(ys) - min(ys))}
                boxes = [best[i] for i in sorted(best)]
                n_text += 1
            fh.write(json.dumps({"id": pid, "boxes": boxes}, ensure_ascii=False) + "\n")
            n_new += 1
    dt = time.perf_counter() - t0
    print(f"{ds.name}: {n_new} photos read in {dt:.0f} s ({dt / max(n_new, 1):.2f} s each); "
          f"{n_text} had text boxes -> {out_f.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
