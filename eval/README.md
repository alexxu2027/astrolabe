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

# Sealed test sets

The sample above and Im2GPS3k have been scored many times while the tool was being built, so choices may have drifted towards them. Two more sets were drawn on 2026-12-21 and are **scored once, at the end of a phase**, and the result is published either way. Code can't score them by accident: `astrolabe.datasets.get` refuses a sealed set unless `ASTROLABE_OPEN_SEALED=1` is set. `sealed.json` holds each list's SHA-256, so any later change shows, and records each opening.

- **Road photos**, `sealed_road.csv`: `scripts/seal_road.py`. OSV-5M test photos from the same shard, one per drive, from no drive used in the sample above and at least 1 km from every photo in it, at most 30 per country. Same license and attribution as above.
- **Road photos by unseen photographers**, `sealed_unseen.csv` (drawn 2026-12-22): `scripts/seal_road.py --unseen`. 310 photos by 189 people who have none in OSV-5M's training list, so a model trained on it can't recognise them. At most 5 per person, otherwise the rules above, and nothing shared with the other two road sets except some photographers. Small, so expect a range of about 6 points either way on a share. Same license.
- **Everyday photos**, list and photos kept locally: `scripts/seal_everyday.py`. Phone photos from Wikimedia Commons under open licenses, taken since June 2024, with the phone's own position. At most 15 per country, 2 per photographer in a country and 6 per photographer overall.

What they can't show: the road set comes from the same source as the training photos, so it measures road photos of the Mapillary kind, and most of its photographers probably have photos in OSV-5M's training list too, which flatters models trained on it (see `results/photographers.md`). People choose what to upload to Commons, so the everyday set leans towards sights and buildings and away from family photos. Searches start from towns of 15,000 people or more, so remote places are thin.

# Object trial

`object_trial_photos.csv` and `object_trial_confirm_photos.csv` list 200 and 150 OSV-5M test photos that are in none of the sets above, with their photographers; the `_boxes.csv` files hold the objects a detector found in them and whether each box was right, judged by eye (`scripts/object_trial.py`, `docs/experiments.md`). Same license and attribution as the road sample.

`road_line_trial.csv` and `road_line_confirm.csv` list 200 OSV-5M test photos each, in none of the sets above, with the colour of the painted centre and edge lines judged by eye: `y` yellow, `w` white, `b` both, `n` none to see, `u` unclear (`scripts/road_line_trial.py`, `docs/experiments.md`). Same license and attribution as the road sample.
