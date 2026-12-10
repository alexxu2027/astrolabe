# Evaluation sample

`osv5m_sample_2000.csv` is a fixed sample of 2,000 street-level images from the **OSV-5M test set, shard `images/test/00.zip`** (50,000 images).

## How it was drawn

`scripts/make_sample.py --n 2000 --seed 42`:

1. Keep the shard's images that have coordinates and a country label.
2. Shuffle with seed 42, then keep only one image per Mapillary sequence, so near-identical frames don't repeat.
3. Take images country by country in rounds (one per country per round) until there are 2,000. This gives 217 countries, with 1 to 11 images each (median 10).

Balancing by country makes the test harder than the raw OSV-5M test set, which leans toward the US and Europe. **Our scores are therefore not directly comparable with the numbers in the OSV-5M paper.** They are comparable across models run on this same sample, which is the point.

## License and attribution

The rows are derived from [OSV-5M](https://huggingface.co/datasets/osv5m/osv5m) (Astruc et al., "OpenStreetView-5M: The Many Roads to Global Visual Geolocation", CVPR 2024), which is released under **CC-BY-SA 4.0**. This file is shared under the same license. The underlying photos come from Mapillary contributors; the `creator_username` column credits each one. The evaluation images are not in this repo; `scripts/fetch_osv5m.py` downloads them. The only photos in the repo are the 24 page thumbnails in `site/img/` (see its README).
