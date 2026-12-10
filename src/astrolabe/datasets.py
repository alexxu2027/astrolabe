"""The evaluation sets, in one place.

  osv5m     2,000 street-level photos from OSV-5M, balanced by country
            (eval/osv5m_sample_2000.csv, committed). Road photos.
  im2gps3k  2,997 everyday Flickr photos (Im2GPS3k), the standard benchmark
            for photos people take. Built by scripts/fetch_im2gps3k.py into
            data/im2gps3k/ (gitignored: the photos keep their owners' licenses).

Each sample CSV has id, latitude, longitude, country and path (relative to the
set's image folder). Results files get the set's tag in their names, so the
OSV-5M files keep the names they had in Phases 1 and 2.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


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


def get(name: str) -> Dataset:
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; choose from {list(DATASETS)}")
    return DATASETS[name]
