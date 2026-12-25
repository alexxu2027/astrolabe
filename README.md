# Astrolabe

[![checks](https://github.com/alexxu2027/astrolabe/actions/workflows/checks.yml/badge.svg)](https://github.com/alexxu2027/astrolabe/actions/workflows/checks.yml)

Astrolabe guesses where a street-level photo was taken, and it shows its reasoning.

Most geolocation systems give you a pin and nothing else. Astrolabe builds its answer in steps you can inspect:

1. **An image model** draws a first probability map of where the photo could be.
2. **Clue readers** look for concrete evidence. In use today: text on signs, which side of the road cars drive on, and our own model for everyday photos. Utility poles and road-line colours were tried and left out, as they added nothing.
3. **A fusion step** combines the map and the clues on a hexagon grid. Each clue's push toward or away from a place is an exact number, so the explanation always matches the map.
4. **Refinement** (later) matches the photo against street-level imagery for one city to narrow it down to a street.

## Status

Phases 0 to 3 are done (fusion of all models with a road-photo switch, text clues, and a "why" line per photo). Phases 0 to 2 delivered the evaluation harness, a side-by-side comparison of four open image models ([results/comparison.md](results/comparison.md)), and probability maps with a heatmap page ([results/maps_comparison.md](results/maps_comparison.md), `site/index.html`). The [case study](docs/case_study.md) (a draft) tells the story in five minutes, including what didn't work. See [HANDOFF.md](HANDOFF.md) for where things stand, and the phase plan below.

| Phase | What | Status |
|---|---|---|
| 0 | Environment, OSV-5M sample, metrics, GeoCLIP baseline | done: GeoScore 2,343, 42% within 750 km |
| 1 | Compare the open image models (GeoCLIP, PLONK, StreetCLIP, OSV-5M baseline) | done: PLONK best, GeoScore 3,525, 56% right country, median miss 158 km |
| 2 | Hexagon map and a static heatmap page | done: PLONK map puts 326x more probability on the true hexagon than an even spread ([results/maps_comparison.md](results/maps_comparison.md), `site/index.html`) |
| 3 | A second test set of everyday photos (Im2GPS3k); text clues (OCR, script, language) and fusion with per-clue explanations | done: on everyday photos PLONK's Flickr checkpoint leads (median miss 168 km), road-trained models fall behind ([results/comparison_im2gps3k.md](results/comparison_im2gps3k.md)); fusing all models into one map, with a road-photo switch that blends two weight recipes, scores 1,248x blind on road photos and 1,421x on everyday photos (best single model 407x and 1,010x; 1,369x and 2,453x now, with the driving-side clue and the everyday-photo model of Phase 4, and the whole photo read for everyday photos) ([results/fusion_comparison.md](results/fusion_comparison.md)); text clues from OCR built but rarely fire; the page (`site/index.html`) shows the combined map with a plain-English "why" per photo |
| 4 | Train our own clue models in PyTorch (driving side, bollards, poles, signs, road lines), checked for honesty; then vision-language-model clues | in progress: a driving-side model is trained and gets 80% right in countries it never saw (guessing gets 50%; [model card](docs/model_card_drive_side.md)); it is part of the combined map, where it raises the right country on road photos from 62.3% to 63.7% and changes nothing on everyday ones ([clue rule](docs/clue_rule.md)); clearly everyday photos are read whole instead of only their middle square, which raises the right country on them from 68.6% to 70.8% ([plan and result](docs/plan_views_everyday.md)); our own model for everyday photos, trained on about 250,000 openly licensed Flickr photos and 35,000 road photos, now carries the most weight on such photos: the true place gets about 47% more probability and the likely area shrinks by a fifth, while the first guess hardly changes ([plan and result](docs/plan_everyday.md)); utility-pole models beat their controls but added nothing to the map, so they are left out; road-line colour added nothing even when read by eye, so no reader was trained ([plan and result](docs/plan_road_lines.md)); an open vision-language model asked where each photo was taken added almost nothing, so it is left out ([trial](docs/vlm_trial.md)) |
| 5 | Live demo with uploads and privacy safeguards (FastAPI, Docker, ONNX) | started: a first version runs on your own computer (`scripts/serve.py`, [plan](docs/plan_demo.md)); no public address yet |
| 6 | Street-level refinement for New York | |

## How it's scored

Each guess is scored by its great-circle distance from the true spot. The report gives:

- the share of guesses within 1 km (street), 25 km (city), 200 km (region), 750 km (country) and 2,500 km (continent),
- the median miss in km,
- the average GeoScore: 5000 × e^(−d / 1492.7) points per image, a GeoGuessr-style score where 5,000 is a perfect guess.

**A caution about the road scores.** 98% of our road test photos are by people who also have photos in OSV-5M's training list, which PLONK's road model and the OSV-5M baseline learned from. For the most active photographers PLONK names the right country 68% of the time; for the 45 photos by photographers it never saw, 7%. That group is small and may be harder, but StreetCLIP and GeoCLIP show no such collapse. So part of the road score is probably recognising who took the photo ([results/photographers.md](results/photographers.md)).

## Setup

Requires [uv](https://docs.astral.sh/uv/). On Windows x64 it installs the CUDA 13.2 build of PyTorch and uses an NVIDIA GPU if there is one. On Windows on ARM it runs natively on the CPU (Python 3.13, ARM64 PyTorch).

```
uv sync --extra priors --extra clues --extra train
uv run python scripts/fetch_osv5m.py            # OSV-5M test labels + one image shard (~2.4 GB)
uv run python scripts/fetch_osv5m_baseline.py   # OSV-5M baseline code, pinned commit
uv run python scripts/make_sample.py            # fixed 2,000-image country-balanced sample
uv run python scripts/find_faces.py --dataset osv5m   # faces to blur; no photo is opened without this
uv run python scripts/run_prior.py --prior plonk   # also geoclip, streetclip, osv5m_baseline
uv run python scripts/score.py                  # metrics and results/comparison.md
uv run pytest
```

A full run takes minutes per model on an RTX 3050 and about an hour or more per model on a laptop CPU.

## Privacy

Astrolabe is for places, not for finding people. Detected faces are blurred before any model sees a photo. All results here were redone that way on 2026-12-22, and it cost little: at most 1.5 points of country accuracy for any model ([results/blur_rerun.md](results/blur_rerun.md)). The face finder is not perfect: in a check by eye of 144 everyday photos, 4 still had a recognisable face, and a search for sideways faces was added because of it. The public demo will show only coarse (city-level) answers for uploads, and nothing uploaded is kept.

## Data and credits

- Evaluation images come from [OSV-5M](https://huggingface.co/datasets/osv5m/osv5m) (Astruc et al., CVPR 2024), licensed CC-BY-SA 4.0. The sample ID list in `eval/` and the 24 photo thumbnails in `site/img/` are derived from it and share that license; each photo's Mapillary contributor is credited on the page.
- The baseline model is [GeoCLIP](https://github.com/VicenteVivan/geo-clip) (Vivanco et al., NeurIPS 2023), MIT license.
