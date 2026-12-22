"""The evaluation sets, in one place.

  osv5m     2,000 street-level photos from OSV-5M, balanced by country
            (eval/osv5m_sample_2000.csv, committed). Road photos.
  im2gps3k  2,997 everyday Flickr photos (Im2GPS3k), the standard benchmark
            for photos people take. Built by scripts/fetch_im2gps3k.py into
            data/im2gps3k/ (gitignored: the photos keep their owners' licenses).

Each sample CSV has id, latitude, longitude, country and path (relative to the
set's image folder). Results files get the set's tag in their names, so the
OSV-5M files keep the names they had in Phases 1 and 2.

Faces are blurred before any model sees a photo, so scripts must read photos
through `Photos`, never straight from disk. Everything saved from blurred
photos (encodings, candidates, OCR) goes under data/blurred/, apart from the
older unblurred files in data/, so the two can't be mixed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
FACES = ROOT / "data" / "faces"  # <dataset>.csv, from scripts/find_faces.py
BLURRED = ROOT / "data" / "blurred"
CACHE = BLURRED / "cache"
CANDIDATES = BLURRED / "candidates"
OCR = BLURRED / "ocr"


@dataclass(frozen=True)
class Dataset:
    name: str
    sample: Path  # the sample CSV
    images: Path  # folder that `path` in the CSV is relative to
    tag: str  # suffix for results files ("" for osv5m)
    label: str


DATASETS = {
    "osv5m": Dataset("osv5m", ROOT / "eval" / "osv5m_sample_2000.csv", ROOT / "data" / "osv5m", "",
                     "OSV-5M street photos (2,000, balanced by country)"),
    "im2gps3k": Dataset("im2gps3k", ROOT / "data" / "im2gps3k" / "sample.csv", ROOT / "data" / "im2gps3k" / "images",
                        "_im2gps3k", "Im2GPS3k everyday Flickr photos (2,997)"),
}

# Test sets nobody scores until a phase is finished (see sealed.py). Kept apart
# from DATASETS so a script that loops over the sets can't touch them.
SEALED = {
    "sealed_road": Dataset("sealed_road", ROOT / "eval" / "sealed_road.csv", ROOT / "data" / "osv5m", "_sealed_road",
                           "Sealed road photos (OSV-5M, unused before)"),
    "sealed_unseen": Dataset("sealed_unseen", ROOT / "eval" / "sealed_unseen.csv", ROOT / "data" / "osv5m", "_sealed_unseen",
                             "Sealed road photos by photographers absent from OSV-5M's training list"),
    "sealed_everyday": Dataset("sealed_everyday", ROOT / "data" / "sealed_everyday" / "sealed_everyday.csv",
                               ROOT / "data" / "sealed_everyday" / "images", "_sealed_everyday",
                               "Sealed everyday phone photos (Wikimedia Commons)"),
}


class Photos:
    """Opens a set's photos with their faces blurred.

    The faces were found beforehand. A photo that was never searched is an
    error, not a photo without faces.
    """

    def __init__(self, ds: Dataset, faces_csv: Path | None = None):
        f = faces_csv or FACES / f"{ds.name}.csv"
        if not f.exists():
            raise FileNotFoundError(f"{f} is missing. Run: uv run python scripts/find_faces.py --dataset {ds.name}")
        rows = pd.read_csv(f, dtype={"id": str})
        self.ds = ds
        self.boxes = {k: g[["x", "y", "w", "h"]].dropna().to_numpy(float) for k, g in rows.groupby("id")}

    def open(self, id: str, path: str) -> Image.Image:
        if id not in self.boxes:
            raise KeyError(f"photo {id} was never searched for faces; run scripts/find_faces.py --dataset {self.ds.name}")
        from .faces import blur_boxes

        with Image.open(self.ds.images / path) as im:
            return blur_boxes(im, self.boxes[id])


def get(name: str, scoring: bool = True) -> Dataset:
    """A set by name. Sealed sets need ASTROLABE_OPEN_SEALED=1, except for work that
    involves no model of ours (finding faces), which passes scoring=False."""
    if name in SEALED:
        if scoring and os.environ.get("ASTROLABE_OPEN_SEALED") != "1":
            raise PermissionError(f"{name} is sealed. Open it once, at the end of a phase, with ASTROLABE_OPEN_SEALED=1, "
                                  "and note it in eval/sealed.json.")
        return SEALED[name]
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; choose from {list(DATASETS)}")
    return DATASETS[name]
