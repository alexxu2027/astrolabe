"""Download the OSV-5M test labels and one test image shard into data/osv5m/.

OSV-5M (https://huggingface.co/datasets/osv5m/osv5m) is CC-BY-SA 4.0.
The full test set is five zips; one shard (~2.25 GB, 00.zip) is enough for Phase 0.

Usage: uv run python scripts/fetch_osv5m.py [--shard 00]
"""

import argparse
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

from astrolabe.pins import DATA

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "osv5m"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", default="00")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)

    csv_path = hf_hub_download("osv5m/osv5m", "test.csv", repo_type="dataset", local_dir=OUT, revision=DATA["osv5m/osv5m"])
    print("labels:", csv_path)

    zip_path = hf_hub_download(
        "osv5m/osv5m", f"images/test/{args.shard}.zip", repo_type="dataset", local_dir=OUT, revision=DATA["osv5m/osv5m"]
    )
    print("shard:", zip_path)

    img_dir = OUT / "images" / "test"
    with zipfile.ZipFile(zip_path) as zf:
        names = [n for n in zf.namelist() if n.lower().endswith(".jpg")]
        print(f"extracting {len(names)} images ...")
        zf.extractall(img_dir)
    print("done:", img_dir)


if __name__ == "__main__":
    main()
