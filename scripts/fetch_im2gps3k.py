"""Download Im2GPS3k, the standard test set of everyday Flickr photos, into data/im2gps3k/.

Im2GPS3k (Vo, Jacobs and Hays, "Revisiting IM2GPS in the Deep Learning Era",
ICCV 2017) is 3,000 Flickr photos held out from the MP-16 training set. The
coordinates file (2,997 rows) is the im2gps3k_places365.csv that research uses.

Sources: the original hosts are gone (TIBHannover/GeoEstimation removed its
files, which some reports describe as an ethics decision; the authors' own
link is a Mediafire file). We use Hugging Face mirrors:
  images  datasets/MatchaMacchiato/img2gps3k   im2gps3ktest.zip (the 2017 release)
  labels  Jia-py/G3-checkpoint                 im2gps3k_places365.csv

The photos carry their Flickr owners' licenses, not the mirror's tag. They are
for local evaluation only: never commit them or put them on the page.

The zip is treated as untrusted: only .jpg files are extracted, by bare file
name, into one folder.

Usage: uv run python scripts/fetch_im2gps3k.py
"""

import zipfile
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

from astrolabe.pins import DATA

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "im2gps3k"
IMAGES = OUT / "images"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    zip_path = hf_hub_download("MatchaMacchiato/img2gps3k", "im2gps3ktest.zip", repo_type="dataset",
                               local_dir=OUT / "_download", revision=DATA["MatchaMacchiato/img2gps3k"])
    csv_path = hf_hub_download("Jia-py/G3-checkpoint", "im2gps3k_places365.csv", local_dir=OUT / "_download",
                               revision=DATA["Jia-py/G3-checkpoint"])

    IMAGES.mkdir(exist_ok=True)
    n = 0
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            name = Path(info.filename).name  # bare name only: no folders, no "../"
            if info.is_dir() or not name.lower().endswith(".jpg") or name.startswith("."):
                continue
            with zf.open(info) as src:
                (IMAGES / name).write_bytes(src.read())
            n += 1
    print(f"extracted {n} images to {IMAGES.relative_to(ROOT)}")

    labels = pd.read_csv(csv_path)
    labels = labels.rename(columns={"IMG_ID": "id", "LAT": "latitude", "LON": "longitude"})
    on_disk = {p.name for p in IMAGES.glob("*.jpg")}
    labels = labels[labels["id"].isin(on_disk)]
    labels[["id", "latitude", "longitude"]].to_csv(OUT / "labels.csv", index=False)
    print(f"labels: {len(labels)} of {len(on_disk)} images have coordinates -> {(OUT / 'labels.csv').relative_to(ROOT)}")

    # The sample file the run and score scripts read. Im2GPS3k has no country
    # labels, so each photo gets the country whose border contains it (the
    # nearest country for photos taken at sea or on a coast the outline misses).
    # scripts/score.py labels guesses the same way. Needs scripts/build_borders.py.
    from astrolabe.borders import Borders
    sample = labels[["id", "latitude", "longitude"]].copy()
    sample["country"] = Borders().country_of(sample["latitude"], sample["longitude"])
    sample["path"] = sample["id"]
    sample.to_csv(OUT / "sample.csv", index=False)
    print(f"sample: {len(sample)} photos in {sample['country'].nunique()} countries -> data/im2gps3k/sample.csv")


if __name__ == "__main__":
    main()
