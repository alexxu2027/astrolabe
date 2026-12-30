# Handoff

Start here when picking the project back up.

## Where things stand (2026-12-25)

- **Phases 1 to 3 are done and in `main`.** Four image models, probability maps on hexagons, and one combined map with a plain-English "why". All published numbers are from the rerun with faces blurred (2026-12-22).
- **Phase 4 is in progress on `phase4-wip`.** Of our own models, the driving side and the everyday-photo model are in the map, and clearly everyday photos are read whole. Poles were trained and left out, and road lines were stopped before training: neither improved the map.
- **The open vision-language model was tried and left out** (2026-12-25): it adds almost nothing to the map with our own everyday model in it. See `docs/vlm_trial.md`.
- **Names on a map, step 1 (2026-12-27): built, tried and left out.** Version 1 stopped at its second check. Version 2 (names sorted by what they are written on) passed on 2,000 new practice photos (40% match near the true place, 3.6 times the comparison), but on the tune photos it gave only +0.010 everyday (bar +0.04) and +0.006 road. 6% of everyday and 1.4% of road photos show a usable name; the first listed spot is within 1 km for 12 of 86. No test half was used. Map data in `M:/astrolabe/names`. See `docs/plan_names.md`.
- **Names on a map, step 2, the exact spot (2026-12-29): built, stopped at its second check.** In the confirming half of the new practice photos, 8 of 2,342 got a spot and 4 of the 8 were right within 300 m (mark 80%). Two of the misses came from a kind of business read as a name ("wine tasting"). Too few photos get a spot anyway: about 17 expected on the test half, where 30 are needed. The rule was not changed afterwards. The test photos (`spots_test`) are downloaded but unread, and no road data was downloaded. See `docs/plan_spots.md`.
- **Our own model for road photos: started 2026-12-29, stopped at its second early check (2026-12-30); waits for Alex.** Small copies are good enough, and four times as many road photos help (+0.13 on `val`), but the result beats the everyday model by only 0.054 where 0.10 was asked. Settings weren't tried yet; the one used learns road photos by heart. Features of 16 of 60 parts are in `M:/astrolabe/features/pe/road320`, every run in `M:/astrolabe/runs/road/tried.jsonl`. See `docs/plan_road.md`.
- **Direction (Alex):** it must work on photos people take, not only road photos, so every result is reported on both test sets.
- **Waiting for Alex's word:** merging Phase 4 to `main`, GitHub Pages, and opening the sealed sets.

This file is a log. Older sections describe how things were on their date.

### How it stood on 2026-12-11

**Phase 3 is done and merged into `main`** (Alex approved 2026-12-11). Steps 3a to 3d are done: a second test set of everyday Flickr photos (Im2GPS3k) with all five image models run on it, real country borders with a land-only background for the maps, a fusion engine that combines every model into one explained map, a road-photo switch that blends two sets of fusion weights per photo (reaches the ceiling: as good as being told the photo type), and text clues from OCR (built and measured; they rarely fire on these photos, so they add little yet). 3e is done too: the page shows the combined map by default with a plain-English "why" line per photo. **Phase 4 is in progress** (Alex said go 2026-12-21; see "Phase 4 progress" below). 4a, 4b and 4c are done. Plans live on branch `phase4-wip`. See "Phase 3" below. Direction change from Alex: the product must work on photos people take, not only road photos, so every result from here on is reported on both test sets.

**Phase 2 is done and merged into `main`** (built overnight 2026-12-10 while Alex was away; Alex reviewed and approved the merge the same day). Each image model now produces a probability map on H3 hexagons, the maps are scored fairly, and a static heatmap page shows them.

**Phase 1 is done and merged into `main`.** All four image models have been run on the same 2,000 photos. PLONK is the default (Alex confirmed 2026-12-10).

### Phase 0: GeoCLIP baseline, on 2,000 country-balanced OSV-5M street images

| Measure | Result | In words |
|---|---|---|
| Within 1 km | 0.15% | street level: almost never |
| Within 25 km | 3.3% | right city: rarely |
| Within 200 km | 18.2% | right region: about 1 in 5 |
| Within 750 km | 42.0% | about right country: about 2 in 5 |
| Within 2,500 km | 69.1% | right continent: about 2 in 3 |
| Median miss | 1,056 km | half the guesses are closer than this |
| GeoScore | 2,345 / 5,000 | GeoGuessr-style points per image |
| Speed | 1.7 s per image | laptop CPU, native ARM64; 27 s to load |

Files: `results/geoclip_metrics.json`, `results/geoclip_predictions.csv` (one row per image).

Notes for reading these numbers:

- The sample is balanced by country (217 countries, at most 11 each), so it is harder than the raw OSV-5M test set. Don't compare it directly to paper numbers; compare models on this same sample.
- GeoCLIP was trained on Flickr photos, not street views, so a street-trained prior (PLONK) should do better. That is Phase 1's question.
- Best countries (median miss under 100 km) are small, distinctive places: US Virgin Islands, Sint Maarten, Barbados, Malta, Hong Kong, the Netherlands. The worst are remote islands and places it confuses with somewhere across the world (Falklands, Comoros, Timor-Leste, Guatemala, Chile).

## Environment

- Laptop: native ARM64 Python 3.13 via uv (`.python-version`). PyTorch 2.15 CPU from the PyTorch index, which has win_arm64 wheels for Python 3.11 to 3.13 only (not 3.14+).
- Desktop (RTX 3050, 8 GB): `pyproject.toml` gives Windows x64 the CUDA 13.2 build of PyTorch 2.15 (`+cu132`), the only CUDA build of 2.15 for Windows. Before this fix every machine got the CPU build, so the 3050 sat idle. Check with `uv run python -c "import torch; print(torch.cuda.is_available())"`. Big files are in `M:\astrolabe` there.
- **torchvision has no Windows ARM wheel.** `pyproject.toml` drops it on Windows ARM only. GeoCLIP needs it just for its training dataloader, which is never imported. x64 machines get it from the same PyTorch index as torch.
- Data lives in `data/` (gitignored): `data/osv5m/test.csv` (labels for all 210k test images) and `data/osv5m/images/test/00/` (shard 00, 50,000 images). The 2.25 GB zip is still there and can be deleted.
- Model weights download to the Hugging Face cache on first run (CLIP ViT-L/14, about 1.7 GB).

## How to rerun

```
uv sync --extra priors --extra clues --extra train
uv run python scripts/fetch_osv5m.py
uv run python scripts/fetch_osv5m_baseline.py
uv run python scripts/make_sample.py
uv run python scripts/find_faces.py --dataset osv5m
for p in geoclip streetclip plonk osv5m_baseline; do uv run python scripts/run_prior.py --prior $p; done
uv run python scripts/score.py
uv run pytest
```

On the 3050 desktop the three Phase 1 models took about 10 minutes in total. On the laptop CPU, plan on hours, and `--batch-size 8` if memory is tight.

## Decisions already made (see the research report in ~/reports)

- Portfolio project, public repo, street-level photos, explainable output.
- Image prior plus checked clues, fused on an H3 hexagon grid with a weighted log-pool, so each clue's effect is an exact number.
- VLM vendor: decided in Phase 4 by testing Gemini Flash vs Claude Haiku on the same ~200 images.
- StreetCLIP (non-commercial license) is allowed, but kept removable.
- Demo: a gallery on GitHub Pages plus uploads with safeguards (coarse answers, no faces, nothing stored, rate limits). The upload back end will run on the Surface Laptop server later.
- Refinement city: New York.
- Brick patterns and shadows are not dedicated detectors. Wall material goes in the Phase 4 VLM clue form. Shadows get a cheap "best case" experiment after fusion exists, using OSV-5M's `captured_at` timestamps.
- Commit and push after each phase.

## Phase 1, the prior bake-off: done (2026-12-10)

### Results, same 2,000 photos

| Model | Right country | Within 25 km | Within 200 km | Within 750 km | Median miss | GeoScore | s / image |
|---|---|---|---|---|---|---|---|
| GeoCLIP | 24.3% | 3.3% | 18.1% | 41.9% | 1,056 km | 2,345 | 1.71 (laptop CPU) |
| PLONK | 56.4% | 10.8% | 54.4% | 71.7% | 155 km | 3,529 | 0.04 (3050 GPU) |
| StreetCLIP | 36.0% | 6.2% | 25.8% | 53.2% | 663 km | 2,810 | 0.10 (3050 GPU) |
| OSV-5M baseline | 54.5% | 21.6% | 51.4% | 64.5% | 174 km | 3,259 | 0.04 (3050 GPU) |

Full table: `results/comparison.md`. In words:

- **PLONK is best overall.** It gets the country right more than half the time, and half its guesses land within 155 km. It also has the best GeoScore by a clear margin.
- **The OSV-5M baseline is close behind and is twice as good at city level** (21.6% within 25 km vs PLONK's 10.8%). Its guess is a point regressed inside a small map cell, which can land precisely; PLONK's guess is the densest of 64 random draws, which blurs fine detail. Worth remembering for fusion: the two may be complementary.
- **StreetCLIP** only ever guesses a country's centre, so read its country accuracy (36%), not its distance rows.
- **GeoCLIP** (trained on Flickr, not street views) is last on every measure, as expected.
- Speed: PLONK's 0.04 s excludes the StreetCLIP encoding it reused from the cache; StreetCLIP's 0.10 s is the real cost of that encoding. The GeoCLIP number is from the laptop CPU, so the speed column mixes machines.

**Default prior: PLONK (Alex confirmed 2026-12-10).** Keep the OSV-5M baseline wired in as a second opinion for Phase 2/3.

Checks done on the desktop runs:

- 16-image smoke test matched the laptop's: GeoCLIP 999 km, StreetCLIP 1,262 km, OSV-5M baseline 321 km identical; PLONK 188 vs 189 km (it samples randomly).
- StreetCLIP on the desktop made the same guess as the laptop's partial run for 984 of the 1,000 photos the laptop had finished. The 16 that differ are low-confidence near-ties (median top probability 0.24 vs 0.36 overall), consistent with GPU vs CPU rounding. The full run was redone on the GPU, so the laptop's partial file is no longer used and has been removed.

### What Phase 1 built

- PLONK, StreetCLIP and the OSV-5M baseline are all built behind the same `Prior` interface (`src/astrolabe/priors/`). All three install and run natively on the Windows ARM laptop.
- Country accuracy is added (`src/astrolabe/countries.py`). It labels each guess by its nearest OSV-5M test image, with the sample itself left out. It matches the true country 99.4% of the time when given the true location.
- `scripts/score.py` scores every predictions file and writes `results/comparison.md`.
- Runs are resumable. `scripts/run_prior.py` saves `results/<prior>_predictions.partial.csv` and the StreetCLIP feature cache (`data/cache/`) every 5 batches, and a rerun carries on from there.
- MIT license added (`LICENSE`).
- 15 tests pass.
- Smoke test on 16 images, median miss: PLONK 189 km, OSV-5M baseline 321 km, GeoCLIP 999 km, StreetCLIP 1,262 km. StreetCLIP only guesses country centres, so it is always coarse.

History: the laptop run was stopped twice for low memory, with StreetCLIP half done. The three full runs were then done on the 3050 desktop after the PyTorch fix above.

## Phase 2, probability maps and heatmap page: done on `phase2-wip` (2026-12-10)

### What was built

- `src/astrolabe/hexmap.py`: `HexMap` and `from_points`. Each candidate point spreads its weight over nearby hexagons with a Gaussian kernel (cut off at 3 bandwidths), plus a "background" share spread evenly over every cell on Earth so nothing is ever zero (Phase 3's log-pool multiplies maps, and a zero would veto a place). Helpers: probability at a place, rank of the true cell, smallest region holding X% of the probability, whether the truth is inside it. 9 tests in `tests/test_hexmap.py`.
- `scripts/build_candidates.py`: saves each model's full spread to `data/candidates/` (gitignored): PLONK 256 equal-weight draws, OSV-5M baseline top 200 cells, GeoCLIP top 1,000 points. About 8 minutes on the 3050. Phase 1 point guesses are untouched.
- `scripts/score_maps.py`: picks each model's bandwidth and background share by log score on the even-id half of the sample, then reports every number on the odd-id half. Writes `results/maps_comparison.md`, `results/maps_metrics.json` (with the full tuning grid) and `results/map_settings.json` (the chosen settings, used by the page and later by fusion).
- `scripts/make_site.py` + `site/index.html` + `site/data.js`: the static page. A summary table, then 24 test-half photos (one per country) with each model's heatmap, the true location, and per-photo stats; a switch flips between models. Open `site/index.html` from disk; no server. Photo thumbnails are in `site/img/` and committed (about 1 MB, CC-BY-SA 4.0, credited on the page).

### Results (H3 resolution 3, cells about 12,400 km², 964 test photos)

| Model | Settings | x blind | Top hexagon right | In top 10 | 50% region holds truth | 90% region holds truth | 90% region size (median) |
|---|---|---|---|---|---|---|---|
| PLONK | 50 km, 10% background | 348 | 24% | 58% | 49% | 83% | 1.2 million km² |
| OSV-5M baseline | 50 km, 30% background | 157 | 30% | 57% | 49% | 91% | 340 million km² |
| GeoCLIP | 100 km, 10% background | 60 | 6% | 21% | 40% | 89% | 14 million km² |

In words:

- "x blind" is how many times more probability the map puts on the true hexagon than an even spread over Earth would (a geometric mean). PLONK's map is the most useful by this measure, which is the one that matters for fusion.
- **PLONK's 50% region is well calibrated** (holds the truth 49% of the time). Its 90% region holds the truth only 83% of the time, so it is a bit overconfident in the tails. A wider background or a land-only background may help.
- **The OSV-5M baseline is right more often at the very top** (30% top hexagon vs 24%), matching Phase 1's city-level finding. But it needed a 30% background share, the largest that scored well (0.5 was tried and was worse): when it is wrong, it is confidently wrong far away. That is why its 90% region covers about two thirds of Earth. Its sharp peak and PLONK's better spread look complementary for Phase 3.
- GeoCLIP is last again.

### Calls I made overnight (Alex to review)

- Resolution 3 for everything. Finer cells (res 4, about 1,800 km²) would matter for city-level work later; log scores at different resolutions are not directly comparable, so this was not tuned.
- The background is spread over every cell on Earth, oceans included. A land-only (or "where street photos exist") background is the obvious next improvement.
- StreetCLIP is not mapped: it only knows country centres, so it fits Phase 3 as a country clue.
- Tuning grid: bandwidths 25 to 400 km, backgrounds 0.001 to 0.5. All chosen settings are inside the grid.
- The page uses OpenStreetMap's public tiles, which is fine for local viewing; a public demo with real traffic should switch to a tile provider that allows it.

### Things that went wrong and were fixed

- The first scoring run failed: candidate ids were saved as Python objects, which need pickle to load. Fixed (saved as plain strings) and the saved files were converted.
- Self-review after step 3 found that a comment I added in `build_candidates.py` had swallowed the `lats`/`lons` arguments on the same line, so a rebuild would have saved files with no coordinates. Fixed in the next commit and checked on 8 images. The files used for the results were not affected (they were converted, not rebuilt).
- The lower-memory version of `from_points` (one block per occupied cell, instead of one matrix that could reach ~800 MB for GeoCLIP) was written after step 1 but committed with that fix commit, not with step 3. The step 3 results were computed with it.
- Report files are now written as UTF-8; Windows' default encoding garbled "km²".

### How to rebuild Phase 2

```
uv run python scripts/build_candidates.py     # ~8 min on the 3050
uv run python scripts/score_maps.py           # ~5 min, 10 worker processes
uv run python scripts/make_site.py            # then open site/index.html
```

## Phase 3: clues and fusion, on road photos and everyday photos (done, merged 2026-12-11)

### Decisions (Alex, 2026-12-10)

- **Not just a GeoGuessr engine.** The end product must handle photos people take (travel shots, shop fronts, plazas), not only road photos. Every result is reported on both test sets; road-only clues (drive side, road lines, bollards) stay in Phase 4 and are not the centrepiece.
- **Second test set: Flickr first**, i.e. Im2GPS3k. Alex's own phone photos may be added later as a real-world check (kept local, never committed).
- **Faces: blur first.** Faces are blurred before any model sees a photo; uploads still get city-level answers only and nothing is stored. (Replaces "reject photos with faces".) Not built yet; planned with the upload work, and its cost on accuracy will be measured.
- **Photos with too little to go on** (indoor, close-ups): say so instead of forcing a guess, using the map's calibration.

### The plan

- 3a. Everyday-photo test set, and every model on it. **Done.**
- 3b. Country layer from Natural Earth borders (public domain) and a land-only background for the maps; relabel Im2GPS3k countries with real borders. **Done.**
- 3c. Fusion engine (weighted log-pool, weights tuned on half and scored on the other half), first with PLONK (both checkpoints), the OSV-5M baseline and StreetCLIP's country guesses; per-source explanation of every answer. **Done.**
- 3d. Text clues: OCR, writing system, language, web endings and phone codes, place names (GeoNames). Measure how often each fires on each test set.
- 3e. A "why" line per photo on the page. Pages stays off. **Done.**

### 3a results: Im2GPS3k (2,997 everyday Flickr photos)

| Model | Right country | Within 1 km | 25 km | 200 km | 750 km | 2,500 km | Median miss | GeoScore |
|---|---|---|---|---|---|---|---|---|
| GeoCLIP | 65.2% | **13.2%** | 32.2% | 48.1% | 66.6% | **82.3%** | 241 km | 3,406 |
| PLONK (OSV-5M, road) | 56.4% | 0.2% | 14.3% | 38.5% | 57.9% | 77.8% | 450 km | 3,022 |
| **PLONK (YFCC, Flickr)** | **66.5%** | 5.8% | **36.5%** | **52.5%** | **67.5%** | 81.9% | **153 km** | **3,471** |
| StreetCLIP (country centres) | 52.0% | 0.0% | 2.6% | 13.6% | 41.8% | 77.5% | 1,149 km | 2,388 |
| OSV-5M baseline | 41.9% | 0.7% | 13.4% | 25.5% | 43.2% | 65.4% | 1,104 km | 2,394 |

Full table: `results/comparison_im2gps3k.md`. In words:

- **The road-trained models fall apart on everyday photos.** The PLONK road model's median miss triples (155 km on road photos, 450 km here); the OSV-5M baseline goes from 174 km to 1,104 km.
- **The Flickr-trained models win here:** PLONK's Flickr checkpoint has the best median miss (153 km) and GeoScore; GeoCLIP is far better at exact spots (13% within 1 km, mostly famous landmarks), which PLONK's random draws blur.
- So there is no single default model: the road PLONK wins on road photos, the Flickr models win on everyday photos. That is exactly what fusion (3c) should handle, by weighting each model per photo rather than picking one.
- Sanity check: GeoCLIP's paper reports 14.1 / 34.5 / 50.7 / 69.7 / 83.8% on Im2GPS3k at the five distances; we get 13.2 / 32.2 / 48.1 / 66.6 / 82.3%. Close enough to trust the photos, coordinates and pipeline. The small gap is likely the paper using extra tricks (e.g. a larger GPS gallery); not investigated.
- Caveats: Im2GPS3k is held out from GeoCLIP's MP-16 training set by design, but near-duplicate photos of landmarks are known to exist across Flickr sets, which may flatter the Flickr-trained models a bit. "Right country" here uses the nearest-OSV-image country rule, which can be wrong near borders; 3b replaces it.

### 3a: what was built

- `scripts/fetch_im2gps3k.py` downloads Im2GPS3k from Hugging Face mirrors into `data/im2gps3k/` (gitignored). The original hosts are gone: TIBHannover/GeoEstimation removed its files (reportedly an ethics decision). The photos keep their Flickr owners' licenses, so they are for local evaluation only: **never commit them or show them on the page**. The per-photo prediction files for this set are gitignored too (they carry Flickr photo and owner ids); only the summary metrics are committed.
- `src/astrolabe/datasets.py`: the two test sets in one place. `run_prior.py` and `score.py` take `--dataset {osv5m,im2gps3k}`; OSV-5M file names are unchanged (re-scoring OSV-5M gives identical numbers).
- `PlonkPrior(checkpoint="yfcc")` (`plonk_yfcc`): PLONK's Flickr checkpoint. It reads DINOv2 image features. PLONK's own pipeline gets DINOv2 through torch.hub, which runs code downloaded from GitHub and needs torchvision (none on the laptop). We load the same weights from Hugging Face instead (`encoders.DinoV2Encoder`). `scripts/check_dinov2.py` downloads Meta's official weights file, opens it as data only, and confirms the Hugging Face weights are **identical** tensor for tensor; the preprocessing was matched by reading PLONK's code and is covered by tests. (A first version of the check ran PLONK's torch.hub path; the permission system blocked it because it executes downloaded code, so it was rewritten this way.) The 1.1 GB official weights file is in `data/cache/` and can be deleted.
- 4 new tests (28 total).

### 3b: country borders and a land-only background (done)

**What was built**

- `src/astrolabe/borders.py` + `scripts/build_borders.py`: Natural Earth 1:10m country borders (public domain) in `data/natural_earth/` (gitignored; rebuild with the script, ~5 s). `Borders.country_of(lat, lon)` gives a point's country (nearest country for points at sea, or "" beyond `max_sea_km`); `Borders.cells(3)` gives each country's H3 cells, counting any cell that overlaps its land so small islands get one. 14,350 of the 41,162 res-3 cells are land. Fusion (3c) will use the cell table to turn country clues into maps.
- Codes match OSV-5M's: Natural Earth folds territories into their parent, so a land piece takes the OSV-5M majority label of the photos inside it when that label is a code Natural Earth lacks (Reunion, Guadeloupe, Martinique, French Guiana, Mayotte, Svalbard, Christmas Island, Caribbean Netherlands). Photo-less pieces within 200 km of a relabelled sibling follow it (Sint Eustatius follows Saba). Restricting relabels to codes Natural Earth lacks stopped bad relabels from noisy labels (an Indonesian island had become "Singapore").
- **OSV-5M's labels are noisy near borders** (they follow the nearest named place: a "Yemen" photo at 53.1° E is in Oman, "Togo" photos at 0.5° E are in Ghana). Real borders agree with them for 94.5% of our 2,000 road photos. So each test set keeps one consistent rule for truth and guesses: OSV-5M keeps its own labels and the nearest-OSV-image rule (Phase 1 numbers unchanged); Im2GPS3k uses real borders for both. `score.py` now always takes the true country from the current sample file.
- `HexMap` takes a `Base`: the background either even over every cell (as in Phase 2) or mostly over land, with a small share (2%) left over every cell so a photo at sea is never impossible. Ranks and regions handle the two tiers of tied cells. With the even base, results are identical to Phase 2 (checked by a test on random maps and by re-running the Phase 2 scoring: every row the same).
- `build_candidates.py` and `score_maps.py` take `--dataset`; `score_maps.py` also `--base {uniform,land}`. Results files: `results/maps_comparison{,_land,_im2gps3k,_im2gps3k_land}.md` and matching settings/metrics JSON. 7 new tests (35 total; the borders tests skip if the border files aren't built).

**Results** (x blind = how many times more probability on the true hexagon than an even spread over Earth; test halves only)

| Model | Road photos, even bg | Road photos, land bg | Everyday photos, even bg | Everyday photos, land bg |
|---|---|---|---|---|
| PLONK (road) | 348 | **414** | 125 | 146 |
| PLONK (Flickr) | 7 | 12 | 561 | 694 |
| OSV-5M baseline | 157 | 214 | 63 | 82 |
| GeoCLIP | 60 | 68 | 1,184 | **1,296** |

- **The land background helps every model on both test sets** (by 10 to 70%), so it becomes the default for fusion. It did **not** fix PLONK's overconfident tails: its 90% region still holds the truth only ~81-83% of the time. That is for fusion's weights to handle.
- **On everyday photos GeoCLIP makes the best map** (1,296x), even though PLONK's Flickr version has the better single guess (153 vs 241 km median). GeoCLIP's maps are sharp and well calibrated (its 90% region holds the truth 91% of the time).
- **PLONK's Flickr version is very poor on road photos** (7x; median miss ~3,100 km). Checked it is not a bug: on the 53 European road photos it misses by a median 408 km, but across the country-balanced sample it guesses "United States" for 12% of photos. Flickr is dominated by the US and Europe. It is a specialist for everyday photos, which is what fusion weights are for.
- Map settings (bandwidth, background) differ by test set for the same model; fusion will need one setting per model across both, or a photo-type signal. Noted for 3c.

### 3c: fusion (done)

- `src/astrolabe/fusion.py`: a weighted log-pool of maps (log p = sum of weight x log p per source, renormalised). Weights are free (not forced to sum to 1), so they also sharpen or flatten the result. Each photo is held compactly as a "stack": one row per cell any source names, plus one row per background tier (land, sea). Tuning maximises the mean log score of the true cell, which is concave in the weights, so the optimum is unique (L-BFGS, weights between 0 and 5). `explain()` splits any answer exactly into one push per source: weight x log(how many times more likely than a blind guess that source rates the cell). `CountryTable` turns a map into country probabilities (border cells split between their countries). StreetCLIP's country guesses become a map by spreading each country's probability over its cells (`country_map`), keeping the top countries up to 99.9% (at most 40).
- `scripts/fuse.py`: **one system for both kinds of photo**, since the product won't know whether a photo was taken from a road. One map setting per model (the best average of the two sets' tune-half scores from 3b), one set of weights tuned on both tune halves together (each set counting equally); everything reported is from the test halves. Also fits weights per test set (what a perfect road-or-not switch would give) and drops each source in turn. Writes `results/fusion_comparison.md`, `fusion_metrics.json`, `fusion_weights.json`, `fusion_examples.md` (explained answers for 8 OSV-5M road photos; nothing per-photo for Im2GPS3k). About 10 minutes on the desktop with 4 workers.
- Memory: a first full run was killed for low memory. Cause: indexing a lazily loaded `.npz` per photo kept a full decompressed copy of the array alive for every photo. Fixed by reading each file once; workers also now rebuild and score maps themselves and return only small numbers. Peak use is now modest.
- 8 new tests (43 total): one source with weight 1 reproduces its map, fused maps sum to 1, the log-pool formula and explanations add up, tuning scores match the full fusion and the gradient is right, country tables.

**Results** (test halves; x blind as before)

| Map | Road photos x blind | Road right country | Everyday x blind | Everyday right country |
|---|---|---|---|---|
| Best single model, shared settings | 405 (PLONK road) | 53.6% | 1,109 (GeoCLIP) | 66.6% |
| Best single model, settings tuned per set (3b) | 414 (PLONK road) | | 1,296 (GeoCLIP) | |
| **Fused, one system** | **788** | 55.6% | 1,224 | 66.1% |
| Fused, weights tuned on that set only | 1,109 | 61.4% | 1,716 | 70.1% |

- **Fusion roughly doubles the road-photo score** and edges out GeoCLIP on everyday photos with the same settings. Honest caveat: GeoCLIP with its own everyday-photo settings (1,296, from 3b) still beats the one-system fusion (1,224) on everyday photos.
- **One-system weights**: PLONK road 0.29, PLONK Flickr 0.33, OSV-5M baseline 0.28, GeoCLIP 0.30, StreetCLIP countries 0.43 (sum 1.6, so it sharpens). Tuned per set they split cleanly: road photos lean on PLONK road, the OSV-5M baseline and StreetCLIP; everyday photos lean on GeoCLIP and PLONK Flickr.
- **A road-or-not switch is worth a lot**: per-set weights give +41% (road) and +40% (everyday) over one system. That is the biggest available gain, larger than any single source adds (dropping StreetCLIP costs road photos 41%; dropping GeoCLIP costs everyday photos 26%). On road photos the one system would actually do slightly better without GeoCLIP or PLONK Flickr: the price of sharing weights.
- **StreetCLIP's country guesses earn their place** on road photos as a country clue (185x alone, and the biggest loss when dropped), even though as a point guess in Phase 1 it was weak.
- **Confidence is usable for abstaining**: when the fused map gives one country at least 80%, it is right 90% of the time on road photos (15% of photos) and 96% on everyday photos (39% of photos). Fairly well calibrated in the middle, slightly overconfident at the top on road photos (95%+ is right 88.5%).
- Fused 50% / 90% regions hold the truth 55-59% / 89-91% of the time, close to honest.
- Quirk seen in the examples: country probabilities come from where the hexagons overlap, so a small country agreed on cell by cell can beat a big one most sources name (a Greenland photo came out "Svalbard, 89%"). Worth revisiting when the page shows country answers.
- Country accuracy here uses real borders for the truth on both sets, so road-photo numbers are not directly comparable with Phase 1's (which used OSV-5M's own labels).

### Plan for the switch and 3d (Alex said go 2026-12-10: plan, then build both, checking and iterating; both built, results below)

**3c+: a "road photo or not" switch for the fusion weights**

What: a small classifier reads the photo's StreetCLIP embedding (already computed for every photo, and for any future upload, because PLONK road and the StreetCLIP clue need it) and gives a probability g that it looks like a road photo. The fusion weights become a blend: g x road recipe + (1 - g) x everyday recipe. Both recipes are fitted together, which stays a convex problem (the weights are linear in the two recipes), so the fit is still unique.

Edge cases and how each is handled:
- *Uploads won't split cleanly into two kinds* (a landmark shot from a car window, a city street taken on foot). The switch is a blend, never a hard either-or, and a hard switch is reported only as a comparison.
- *The classifier could learn the test sets, not the scene.* It is trained to tell OSV-5M from Im2GPS3k, which also differ in cameras, compression and era. Checks: (1) compare with a zero-shot version that uses only two text prompts ("a photo taken from a car on a road" vs "a photo a person took"), which can't learn camera quirks; (2) look by eye at the Im2GPS3k photos it calls road-like and the OSV-5M photos it calls everyday (locally only).
- *Overconfident switch, over-trusted.* Fitting the recipes on switch outputs the switch has already seen would make it look perfect. So the recipes are fitted on out-of-fold switch outputs (5-fold within the tune half), and the switch is regularised (strength picked by cross-validation).
- *Unequal set sizes.* Classes are balanced, so the switch starts from 50/50, not from "most photos are everyday".
- *Honest scoring.* Switch and recipes use the tune halves only; every reported number is from the test halves.
- *Future headaches.* Everything needed at run time (map settings, both recipes, switch parameters) is saved in one file, `results/fusion_model.json`, with a small loader (`fusion.FusionModel`), so the page and a later upload path use exactly what was scored. The explanation of each answer includes the switch ("looks 85% like a road photo").
- *Regression check.* With the switch fixed at a constant, results equal the one-system 3c numbers.

**3d: text clues**

What: read text in the photo, and turn it into country (or place) clues that join the fusion as extra sources, each with its own weight in each recipe.
- OCR: EasyOCR (Apache 2.0, PyTorch, runs on the 3050). Its text finder runs once per photo; its readers are per writing system, so each found text box is read by a set of readers (Latin, Cyrillic, Arabic, Devanagari, Chinese, Japanese, Korean, Thai, and others it supports) and the most confident reading wins. Raw text stays in `data/` (gitignored), never committed: on everyday photos it can include names and phone numbers.
- Clues: (1) **writing system** from the characters' Unicode blocks (e.g. Thai, Hangul, Georgian); (2) **language** of longer Latin-script text; (3) **web endings** (.de, .com.br) and **phone country codes** (+49); (4) **place names** matched against GeoNames towns (CC BY 4.0).
- Country tables come from published data, not hand lists: language and script shares per country from Unicode CLDR (via the `babel` package), phone codes from `phonenumbers`, web endings from ISO codes.

Edge cases and how each is handled:
- *No text, or the clue doesn't fire* (most photos). A clue that doesn't fire is left out of the sum, which is the same as a flat map, so it changes nothing. Tuning sees exactly the same rule.
- *Clues are likelihoods, not answers.* "Cyrillic" is a map of how likely Cyrillic is in each country (high in Russia, Bulgaria, Serbia, low elsewhere), so the image models' opinion is not counted twice and a weak clue (Latin) does little.
- *Misleading text:* English and brand names are everywhere (Coca-Cola, "hotel", "parking"); Chinatowns; tourist signs; foreign number plates on trucks. Handled by: Latin script alone is not a clue; language needs enough words and a confident detector; each clue keeps a background share and a tuned weight, so a wrong clue can't veto the right country.
- *Vanity web endings* (.co, .io, .tv, .me, .ai, .fm and similar) are ignored; .com/.org/.net are not clues.
- *Place-name false matches* ("Nice", "Split", "Bath", "Mobile", "Victoria", shop names): only capitalised whole words, a minimum length, common words in that language excluded, a population threshold, and a name that fits several places is spread over all of them by population. The match rate and how often it is right are reported, and the clue is dropped if it hurts.
- *OCR errors:* a minimum reader confidence, and every number is reported against the test half.
- *Cost:* OCR is the slow part (estimated 1 to 2 s per photo, about 2 hours for both sets), cached to disk once.
- Report for each clue: how often it fires on each test set, how often its top country is right when it fires, and what the fusion gains with it versus without it.

### 3c+: the road-photo switch (done)

- `fusion.Gate` (a small logistic regression, numpy/scipy only), `fusion.gated` / `blend` (two recipes, still one convex fit), `fusion.FusionModel` (loads `results/fusion_model.json`: sources, map settings, both recipes and the switch, i.e. everything needed at run time, so the page and a future upload path use exactly what was scored). `scripts/fuse.py` fits both switch versions, fits the recipes on out-of-fold switch outputs, and reports learned, zero-shot, hard and per-set-ceiling side by side.
- **Result: the switch reaches the ceiling.** Road photos 788 -> 1,101 x blind (ceiling 1,109), everyday photos 1,224 -> 1,683 (ceiling 1,716). Right country 55.6% -> 61.9% (road) and 66.1% -> 69.9% (everyday). Best-cell miss 173 -> 117 km (road), 144 -> 92 km (everyday).
- **The zero-shot switch is used, not the learned one,** although the learned one scores ~1% higher. Checked by eye: the learned switch tells the two test sets apart (99.9%), not road scenes from others. It called a highway shot from a car (in the everyday set) 4% road-like, and road-set photos of a colonnade and a lake road photos. The zero-shot switch (StreetCLIP similarity to 3 road prompts minus 5 everyday prompts, then 2 fitted numbers) got those right, can't learn camera or compression quirks, and real uploads come from neither set. It puts 95.6% of road photos and 96.8% of everyday photos on the right side.
- Recipes (road / everyday): PLONK road 0.42 / 0.04, PLONK Flickr 0.05 / 0.51, OSV-5M baseline 0.36 / 0.05, GeoCLIP 0.03 / 0.60, StreetCLIP countries 0.68 / 0.21, text writing system 0.16 / 0.23, text language 0.08 / 0. A soft blend beats an all-or-nothing switch slightly (1,101 vs 1,090; 1,683 vs 1,672).
- Confidence for a "not sure" answer: when the switched map gives one country at least 80%, it is right 92.9% of the time on road photos (19% of photos) and 96.3% on everyday photos (44% of photos).
- Check: with the switch fixed at 0.5 the fit equals the one-system fit exactly (tune log score -3.6896 both).

### 3d: text clues (done; they rarely fire)

- `scripts/run_ocr.py`: EasyOCR on the GPU, 0.2 s per photo. Its text finder runs once; 12 readers (Latin, Cyrillic, Arabic, Devanagari, Bengali, Thai, simplified and traditional Chinese, Japanese, Korean, Telugu, Kannada) read each box and the most confident reading wins. Output `data/ocr/<set>.jsonl`, local only (text on everyday photos can include names and phone numbers). EasyOCR has no Greek, Hebrew, Georgian, Armenian, Khmer, Lao, Myanmar, Sinhala or Ethiopic; its Tamil model fails to load (size mismatch).
- `src/astrolabe/textclues.py`: writing system, language (lingua), web endings and phone codes (`phonenumbers`), place names (GeoNames cities15000, `data/geonames/`, downloaded by hand; see the module). Country tables from Unicode CLDR via `babel`. Every clue is a likelihood map (`fusion.likelihood_map`: each cell gets its country's value, not divided by country size); a clue that doesn't fire is a flat map (a zero column in the stack), so it changes nothing.
- Problems found and fixed while iterating:
  - Readers invent their own script from noise (other-script digits like ٥ and २, repeats like 川川 and ШШШ, two-letter fragments). The first version's writing-system clue was right on 10 of 61 everyday photos. Now only letters count, readings need 70% confidence and 3 different letters (2 for Han, Hangul and kana), at least one letter that can't pass for Latin, and one script holding two thirds of the evidence. After that it fires on 19 everyday photos and fits the truth on 74%.
  - Some OSV-5M road photos carry a capture-app watermark naming a Swedish website (Motormännen / Roadroid). It reveals the test set's source, not the place; known capture watermarks are dropped.
  - Reading the 512 px road photos at double size was 5x slower and found almost nothing extra (tried on 150), so photos are read at their own size.
  - English was first excluded from the language clue; letting it in (CLDR already gives it high shares in many countries, so it is weak) raised the language clue to 28 fires on everyday photos, fitting the truth 82% of the time. Tuning gives it a small weight on road photos only.
- **Result: text clues barely fire, so they add almost nothing yet.** Only 169 of 2,000 road photos and 739 of 2,997 everyday photos have any text box, and only 133 everyday photos have 20 or more confidently read Latin letters, mostly English or garbled. Some clue fires on 0.3% of road photos and about 2% of everyday photos. Where they fire, the fused score rises 1-2% (everyday 1,184 -> 1,200 x blind). Each clue's weight rests on only about a dozen tune photos where it fired, so the weights are rough. Web endings and phone codes fired on 2 photos (both wrong); place names on 8 (57% right on everyday photos) and got weight 0.
- My read: the bottleneck is reading, not the clue logic. Road photos are small and rural; everyday photos have little legible text, and EasyOCR misreads much of what there is. A stronger reader (a vision-language model, already planned for Phase 4) is the way to make text pay off; the clue plumbing is ready for it.
- 13 new tests (53 total): writing-system noise cases, CLDR tables, web endings and phones, watermarks, flat maps for clues that don't fire, likelihood maps, the switch, the run-time model file.

### 3e: the "why" line on the page (done)

- `src/astrolabe/sources.py`: the sources and how one photo's map is built for each, moved out of `scripts/fuse.py` so the page and the scoring share one code path. Checked: re-running `fuse.py` after the move gives byte-identical results files.
- `src/astrolabe/why.py`: `explain_photo` turns the exact per-source pushes into a sentence. A confidence word ("confident" at 80%+, "fairly sure" at 50-80%, otherwise "Not sure. Best guess ..."), backed by the measured calibration; which recipe the switch chose; the main support; any text read; and other views (a source whose own pick was another country). 5 tests.
- `scripts/make_site.py` now builds every view from `results/fusion_model.json` and `sources.source_maps`, the same maps that were scored (land background, shared settings; the Phase 2 per-model settings are no longer used on the page). Views: All combined (default), PLONK road, OSV-5M baseline, GeoCLIP, PLONK Flickr. Each card has the why line and an expandable "How each source voted" table. The summary table comes from `results/fusion_metrics.json`, and a note gives the everyday-photo numbers, which can't be shown as photos (not ours to publish).
- On the 24 gallery photos: 7 confident, 4 fairly sure, 13 not sure; the right country 16 times out of 24. The sample is balanced by country, so it is full of hard places.
- Checked by screenshots in headless Edge at desktop width and inside a 390 px frame (headless Edge won't go below a ~490 px window, so a plain narrow screenshot is cropped, not the page). The view buttons now wrap on phones. GitHub Pages stays off.

## Phase 4 plan: train our own clue models (planned 2026-12-11, not started)

Direction from Alex (2026-12-11): this is a portfolio piece that should show real data handling and model training (PyTorch and the tools job postings ask for), so prefer the harder route of building and training our own models over calling ready-made ones. Alex said go 2026-12-21.

Why trained models: a vision-language model (VLM) knows geography, so its "clues" can secretly be guesses of the place. A small model trained on cut-outs of one object (a bollard, a road line) never sees the whole scene, so it can't recognise the place; and a driving-side model can be tested on countries it never saw. Training data research (2026-12-11):
- OpenStreetView-5M's training half: ~5M road photos, CC BY-SA, each with country, driving side, climate, land cover, soil and distance to sea. Labels are per country, so they need tricks (below) to stop models learning "this looks like Japan".
- Mapillary Vistas 2.0: 25k street photos, 124 object classes incl. utility poles and lane-marking types (a bollard class is unconfirmed); a trained Mask2Former on Hugging Face. Research edition likely **non-commercial**: keep removable, like StreetCLIP.
- Mapillary Traffic Sign Dataset (~100k photos, 300-400 sign classes, academic use); Global License Plate Dataset (5M images, 74 countries, likely CC BY-NC-ND, country labels and download unconfirmed); no global architecture-by-country dataset (WikiChurches is Europe's churches only); GeoRC (800 expert GeoGuessr reasoning chains) is useful to check our "why" lines, too small to train on.

Steps:
- **4a. Face blurring.** A small local face detector blurs faces before any model sees a photo (Alex's privacy decision). Measure what it costs the existing models.
- **4b. Data pipeline.** Stream part of OSV-5M's training half one chunk at a time: shrink each photo to training size, keep a country-balanced selection (target ~150k photos, ~3 GB), delete originals as we go (the disk has ~54 GB free). Metadata in **Parquet**, queried with **DuckDB (SQL)**. A manifest records exactly which photos went into training.
- **4c. Driving-side model.** Fine-tune a pretrained network (**timm**) in **PyTorch** with a hand-written training loop: mixed precision (the 3050 needs it), checkpoints, a class-balanced data loader, `torch.compile`. The mirror trick: flip each photo left-right and swap its label, so recognising the country stops helping. Honesty tests: whole countries held out of training (does it still work there?), the mirror test, and **Grad-CAM** heatmaps showing whether it looks at the cars and lane lines.
- **4d. Object-style models.** The Vistas-trained detector finds poles, bollards, signs and road lines; the pipeline cuts them out; a small model learns which countries each style comes from, from cut-outs only (honest by construction). Fine-tuning strategies on show: freeze then unfreeze layers.
- **4e. Calibration and fusion.** Temperature scaling so 80% means 80%; each model joins the fusion as a new source (tuned weight, ablations, both test sets). Optional: **distil** a small fast model for the CPU-only upload server.
- **4f. The page.** The why line points at the evidence: show the bollard or road line found, "looks like ones in the Netherlands and Belgium" (road photos only).
- **4g. Later, with API keys:** the VLM bake-off (Claude Haiku, maybe Gemini Flash, and a local open model) for text and fuzzy everyday-photo clues (materials, vegetation), with the honesty checks planned earlier: never ask "where", check against OSV-5M's labels, the mirror test, the "knows the place" test. Defaults until Alex decides: nothing sent to outside services, no spending, no "AI's own guess" source.

Tools and practices, each with a real job (what employers look for, per Alex 2026-12-11):
- PyTorch (own training loop), timm and torchvision, Hugging Face (transformers, datasets, Hub), computer vision (segmentation, cut-outs, Grad-CAM), NumPy / pandas / scikit-learn.
- Hydra configs and fixed seeds for reproducible runs; experiment tracking (**TensorBoard** to start, no account needed; Weights & Biases or MLflow later if Alex makes an account).
- A model card per trained model (data, tests, failure cases) and training curves in the README.
- **ONNX** export and ONNX Runtime for fast CPU inference on the laptop server.
- **GitHub Actions** running the tests and a linter on every push.
- Skipped on purpose: PyTorch Lightning (hides the training loop), DVC (the manifest is enough), Optuna (the 3050 can't afford big searches), Spark and Kubernetes (don't fit one machine).

Estimated effort: 1 to 2 weeks; training runs take hours. Some clues may turn out weak (poles might only narrow things to a region); report that honestly.

Decisions waiting for Alex:
- OK to use the non-commercial Vistas detector (kept removable).
- Later: API keys and a spending cap for 4g; Weights & Biases account; publishing trained models on Hugging Face Hub (under Alex's name; only models trained on CC BY-SA data, or with a licence note).

## Phase 4 progress

### 4a: face blurring (done 2026-12-21)

- `src/astrolabe/faces.py`: YuNet (OpenCV model zoo, MIT, runs on the CPU) finds faces at two sizes; each is shrunk to 5 x 5 colour blocks and smoothed, so the detail is gone, not just hidden.
- `scripts/find_faces.py` finds a detected face in 1,119 of the 2,997 everyday photos and 39 of the 2,000 road photos. 120 detections were checked by eye: mostly real faces, plus harmless extras such as statues. Misses were measured on 2026-12-22, see below.
- `scripts/blur_cost.py`: the same 500 everyday photos with faces, as they are and blurred. Share of guesses within 200 km (`results/blur_cost_im2gps3k.json`):

| Model | As is | Blurred | Change in points (95% range) |
|---|---|---|---|
| PLONK (YFCC) | 50.4% | 47.8% | -2.6 (-4.6 to -0.8) |
| GeoCLIP | 47.2% | 44.8% | -2.4 (-4.8 to 0.0) |
| PLONK (OSV-5M) | 35.2% | 34.4% | -0.8 (-3.4 to 1.8) |
| OSV-5M baseline | 21.0% | 20.2% | -0.8 (-2.6 to 1.0) |
| StreetCLIP | 12.6% | 13.2% | +0.6 (-1.0 to 2.2) |

- Only PLONK (YFCC)'s drop is clearly more than chance. With faces in 37% of everyday photos, the cost over the whole set should be about 1 point for the top two models. Not tested on road photos.
- **Connected 2026-12-21, but Phases 1 to 3 are not rerun yet.** Every script now reads photos through `datasets.Photos`, which blurs the faces and refuses a photo that was never searched; a test checks that no script opens evaluation photos directly. Everything made from blurred photos is saved under `data/blurred/` (encodings, candidates, OCR), so it can't mix with the older files in `data/`. The older files are kept.
- **Until the rerun, `score_maps.py`, `fuse.py` and `make_site.py` stop with a missing-file error, and all published results still come from unblurred photos.** The rerun waits for Alex. Order: `run_prior.py` for each model and test set, `score.py`, `build_candidates.py`, `run_ocr.py` (before `fuse.py`: without it the text clues are switched off with only a printed note), `score_maps.py`, `fuse.py`, `make_site.py`.

### 4b: training photos (done 2026-12-21)

- `scripts/build_train_set.py` works through 20 of OSV-5M's 98 training zips one at a time (download, pick, blur faces, shrink to 320 px, write a Parquet manifest, delete the zip). It took about 30 minutes and can be stopped and restarted. Files go in `M:\astrolabe`; set `ASTROLABE_BIG` for another place.
- Result: **216,585 photos, 215 countries, 8.4 GB**, at most 2,500 per country; 155 countries have 100 or more; 45,960 photos (21%) are from left-driving countries. No photo or Mapillary sequence is shared with the OSV-5M test set. No unreadable photos; 500 random files opened fine.
- **OSV-5M's `drive_side` column is wrong** for Great Britain, Tanzania, Brunei, Macau, the Falklands, both Virgin Islands and Christmas Island (marked as driving on the right). `src/astrolabe/driving.py` replaces it. Checked 2026-12-21 against Wikidata's driving side (P1622): they agree for every country in the training photos (Wikidata lists Argentina under both sides, for its past).
- One photo per drive holds only inside each zip: the 216,585 photos come from 152,831 drives. Validation splits by map cell, so a drive that crosses a cell edge can touch both sides; the held-out countries don't have this problem.
- The manifests are not committed; the script rebuilds the same pick from its seed.
- Rebuild: `uv sync --extra priors --extra clues --extra train`, get `train.csv` from the OSV-5M dataset into `M:\astrolabe\osv5m_train`, then `uv run python scripts/build_train_set.py`.

### 4c: driving-side model (done 2026-12-21)

- `src/astrolabe/driveside.py`, `scripts/train_drive_side.py` (`conf/drive_side.yaml`), `scripts/explain_drive_side.py`. Results in `results/drive_side.json`, summary in `docs/model_card_drive_side.md`. Weights, curves and the heatmap sheet are in `M:\astrolabe\runs\drive_side` (not committed).
- **80.1% right (95% range 77.8 to 82.3) on ten countries it never trained on**, 81.0% in familiar ones; guessing scores 50%. The surest half is right 95.9% of the time. The heatmaps sit on the road and traffic.
- Overfitting starts after the second pass: training accuracy keeps rising, unseen countries don't.
- Not in the fusion yet. `torch.compile` was left off and not tried.

### Sealed test sets (started 2026-12-21, Alex said go)

- `eval/README.md` explains them; `src/astrolabe/sealed.py` has the rules; `datasets.get` refuses a sealed set unless `ASTROLABE_OPEN_SEALED=1`. Score each once per phase and note it under "opened" in `eval/sealed.json`.
- **Road: drawn.** `scripts/seal_road.py`: 3,889 photos, 163 countries. Nothing shared with the earlier sample or our training photos.
- **Everyday: drawn 2026-12-22.** `scripts/seal_everyday.py` (`search`, `pick`, `download`): 1,658 phone photos from Wikimedia Commons, 1,148 photographers, 204 countries, faces found. List and photos stay on this PC.

### Next, to keep the scores honest

1. Done: the everyday sealed set. Still open: add photos of Alex's own as a separate small set if offered (kept on this PC).
2. Rerun Phases 1 to 3 with faces blurred, as the new baseline. `uv run python scripts/rerun_all.py` does every step in order, picks up where it stopped, and won't start while a game holds the graphics card; `--list` shows progress and `--compare` writes the before and after table.
3. Before fusing driving side: `uv run python scripts/train_folds.py` trains five versions, each skipping a fifth of the countries (43,317 photos per group), so every photo is judged by a model that never saw its country. About 80 minutes each; needs a free graphics card; safe to stop and restart. **Done 2026-12-23.**
4. The rule for keeping a clue is in `docs/clue_rule.md` (code: `src/astrolabe/keep.py`), written before any trained clue was fused. `fuse.py` now also saves each test photo's score to `data/blurred/` so clues can be compared photo by photo.
5. Calibration: done 2026-12-22 (`scripts/confidence.py`, under "Confidence" below).

### Ready for the driving-side clue (2026-12-22)

- **Clue code (since switched on; `--clue` is now `--without`, see below):** `sources.side_clue` turns the model's answer into a map clue; `fuse.py --clue drive_side` adds it and writes to `results/with_drive_side/`; `why.py` mentions the side when the model is at least 80% sure. Order once the five models exist: `predict_drive_side.py` per test set, `fuse.py`, `fuse.py --clue drive_side`, `judge_clue.py`.

### Foundations fixed before the blurred rerun (2026-12-22)

A full outside review of the repo came first. What changed, and what was measured (on the old, unblurred maps, in a scratch folder):

- **Photographer split.** `src/astrolabe/halves.py` puts each photographer in one half only. The clue rule's range now redraws photographers as well as countries (`docs/clue_rule.md` says why it changed). By itself this moves the scores little: right country 61.9% to 62.5% on road photos and 69.9% to 69.7% on everyday ones; x blind 1,101 to 1,259 and 1,683 to 1,512. **After the rerun, compare with these new-split numbers, not the published ones,** or the split gets mistaken for an effect of blurring.
- **Road scores lean on photographers the models trained on.** `scripts/photographers.py`, `results/photographers.md`. This is about the models' own training, so our split can't fix it. `eval/sealed_unseen.csv` (Alex said yes, 2026-12-22) is a third sealed set for this: 310 road photos by 189 photographers with none in that training list.
- **Sideways faces.** The face finder also searches the photo on its left and right side (score 0.7 or more). On the same 180 photos as before it finds 4 of about 7 missed faces and adds a needless blur to 13 photos, mostly tiny. All test sets were searched again; the training photos were not, as no missed face was seen in the 36 road photos checked.
- **Coordinates printed on road photos: small, left alone.** 18 of 2,000 photos carry readable ones. Covering them made no clear difference to PLONK, GeoCLIP or StreetCLIP. The OSV-5M baseline lost over 100 km on 4 of the 18, and not when a plain patch was covered. At most that is 4 photos in 2,000.
- **Photos on their side or upside down.** The driving-side model falls from 74% right to 52 to 57% (200 photos, turned on purpose), but its certainty also drops from 83% to about 60%, so it does little harm. How common such photos are is not measured; 2 of the 36 road photos looked at were turned.
- **Confidence.** `scripts/confidence.py` fits one curve on the tune halves and `why.py` uses it once `results/confidence.json` exists. Test halves: "confident" (90% or more) was right 94% of the time on road photos (17% of them) and 99% on everyday ones (37%); "fairly sure" (70% or more) 83% and 87%; the rest say "not sure" and are right 47% and 41%. Alex confirmed the 90% and 70% targets.
- **The blurred rerun is done (2026-12-22), and these are now the published numbers.** Blurring cost at most 0.2 points of country accuracy on road photos and 0.5 to 1.5 on everyday ones (`results/blur_rerun.md`). The combined map, against the old maps on the same new split: right country 62.5% to 62.4% on road photos and 69.7% to 68.6% on everyday ones; x blind 1,259 to 1,248 and 1,512 to 1,421; best-cell miss 113 to 114 km and 113 to 119 km. The page shows 24 new photos because the test half changed.
- **The driving-side clue passed its rule on the first try (2026-12-23).** Judged once, with models that never trained on the photo's country: road gain +0.069 (+0.035 to +0.103), everyday +0.002, not hurt. Right country on road photos 62.4% to 63.8%, typical miss 114 to 109 km. **Switched on 2026-12-23** in the published fusion, confidence and page (Alex's go). `scripts/fuse.py --without drive_side` leaves it out and writes to `results/without_drive_side/`; `judge_clue.py` compares the two. A live photo will get the average of the five models (Alex's go); that average is scored now (see "Live photos" below). With the clue in, on the test halves: "confident" is right 95% of the time on road photos (19% of them) and 99% on everyday ones (37%); "fairly sure" 81% and 88%; "not sure" on 60% and 48%. Seen on the page: the model can be very sure on an empty dirt road (Burundi, 96%, right) and is sometimes wrong (Guinea-Bissau, 84% left).
- **More photos did not help the driving-side model** (80.3% with 60 shards against 80.1% with 20, same number of steps), so the limit is something else: how much of the road a small photo shows, the network, or photos with nothing to read.
- **The scene model reads land cover in unseen countries, not soil or distance to the sea; climate is unclear** (`scripts/check_scene.py`, `results/scene.json`). It is not in the fusion. If any of it is tried as a clue, land cover first, and climate only under the clue rule.
- **Clue code tried at full size.** `fuse.py`, `fuse.py --clue drive_side` and `judge_clue.py` ran on all photos with random made-up clue answers. The rule refused that clue (gain -0.002), and the main process peaked at 5.4 GB, with or without it. `fuse.py --clue` writes to `results/with_drive_side/`; `why.py` mentions the side when the model is at least 80% sure.
- **Versions pinned** in `src/astrolabe/pins.py`; every loader was run once with its pin. **GitHub Actions** runs ruff and the tests on every push.
- **Sealed sets:** the scorer that was missing here is now `scripts/open_sealed.py` (see below).

### Object trial (2026-12-23): poles pass, signs and bollards don't

- `scripts/object_trial.py`, `results/object_trial.json`, boxes and judgements in `eval/object_trial_*.csv`. Grounding DINO on road photos outside every test set; the bar was 80% of boxes right and the object in 15% of photos.
- **Utility poles pass on the second try:** 86% right and in 25% of 150 new photos, at a certainty of 0.35 fixed beforehand. The first try missed the bar (66% right on its check half).
- **Signs are found well but are rare** (9% of photos), and **bollards almost never appear** (2 boxes in 200 photos). GeoGuessr players can turn and drive around until they see one; we get one photo.
- **Road paint** shows in close to half of the 60 photos looked at whole (a rough count by eye), so line colour and style could reach more photos than any of these objects.
- Next (started, see below): cut out poles from road photos in many countries and train a model on the cut-outs, judged under `docs/clue_rule.md` with models that never saw the photo's country group where possible. Only pole types shared by several countries can be tested on unseen countries, so this clue needs its own plan first. The full-size training photos were not kept, only 320 px copies, so cut-outs need a new download.

### Road-line trial and pole photos (2026-12-23, Alex said go for both)

- **Road lines: ready-made models miss the bar twice, both times on yellow** (`scripts/road_line_trial.py`, `results/road_line_trial.json`, labels in `eval/road_line_*.csv`). SigLIP 2: yellow right 6 of 12. Grounding DINO on 200 new photos: yellow right 12 of 16, white 90%. About half of road photos show a line and 15% a yellow one, so the clue is worth having, but it needs a reader of our own. The 400 labelled photos can test one; the settings above should not be tuned further on them.
- **Decided 2026-12-23: build our own reader, after poles.** Plan in `docs/plan_road_lines.md`. The sourced table of line colours is built (`scripts/build_line_colours.py`): good enough for centre lines, too thin for edge lines. No model yet. (Stopped 2026-12-24, see below.)
- **Sealed-set scorer is ready, the sets are still shut:** `scripts/open_sealed.py`. `--check` lists what stands in the way, `--rehearse` proves the scorer against saved scores (passed 2026-12-23; must be rerun after any change to the fused model), `--open` is the one real run and needs Alex's word. It records the opening before any model sees a photo.
- **Live photos, driving side:** `driveside.LiveDriveSide` averages the five models. Scored 2026-12-24 by `scripts/score_drive_side_live.py`: 82% right (78 to 86%) on photos from map areas no model saw; four of the five had seen the country, as with a real upload, so don't compare it with the scores for unseen countries. That is about the same as each single model (81%), and its confidence is off by 1.5 points on average (`results/drive_side_live.json`).
- **Poles: tried and left out (2026-12-24).** The models beat their off-pole controls clearly (`results/poles_check.json`), but the fusion gave them no weight on road photos and the test half showed no gain (`docs/clue_rule.md`, `results/with_poles/`). `poles` stays out of `TRAINED_SOURCES`. Don't try new versions without a new reason; each one counts as a try.
- **What the pole work left behind:** 40,388 training photos at full size (`M:/astrolabe/train512`), pole boxes (`M:/astrolabe/poles`) and ten models (`M:/astrolabe/runs/poles`). The road-line reader can use the same photos.
- **Backup:** all trained models and the pole boxes were copied to `G:/astrolabe_backup` (Alex's T7) on 2026-12-24 and every file checked. A one-time copy, without photos.
- **Road lines: stopped before training (2026-12-24).** `scripts/road_line_worth.py` used colours read by eye on 400 tune photos and found no gain (0.0005, range -0.010 to +0.010). Details in `docs/plan_road_lines.md`. **Try this kind of check first for any new clue:** it takes under an hour and no training.
- **Next is Alex's choice.** Left in the plan: a model for everyday photos (needs its own plan), then the live demo.
- Seen on the way: in 1 of these 400 photos the face finder blurred most of the road by mistake. About 1 in 20 is upside down.

### Everyday-photo model (started 2026-12-24, Alex's go): version 1 is in use

Plan, bars and the list of scored versions: `docs/plan_everyday.md`. Photos: `docs/data_yfcc.md`. Vision-language model: `docs/vlm_trial.md`.

- **Power cut on 2026-12-24 at about 10:34.** All jobs stopped. The newest photo archives, the PE features and the saved everyday answers were checked and are readable; only the unfinished photo batch 016 was lost. Restarted at about 16:50.
- **Track A, photos: done (2026-12-24, 19:17).** All 26 batches, 250,502 photos by 37,582 photographers. The checks passed: no photographer in two splits or in Im2GPS3k, no near-copy of a test photo left. Six train photos look like a `val` or `dev` photo and are left out when the photos are loaded.
- **Track B, our own model:** features are done for all 26 batches (PE only). Three rounds of settings on `val` (`sweep_e2`, `e3`, `e4.log`): with seven times the everyday photos it no longer learns by heart, and narrow targets (`soft_km` 25) with small cells were best. Version 1 (`runs/everyday/v1`, settings in `conf/everyday.yaml`): right country 61.3% on `val`, 61.5% on `dev`, 63.5% on training photos. **It passed the cheap check by a wide margin** (everyday +0.411, range +0.218 to +0.642, against the new published map; leak checks clean, see `docs/plan_everyday.md`). On road photos it only helps for photographers it trained on. **Scored once on the test halves (Alex's go): it passes** (everyday +0.383, range +0.172 to +0.650; road +0.023). The map gets sharper; the right country (70.8% to 71.7%) and the typical miss (106 to 109 km) hardly change. Wired in as the clue `everyday` (`predict_everyday.py`, `fuse.py --with everyday`), no weight in the road recipe. **Switched on 2026-12-25 (Alex's go)**, after the certainty was checked on the tune halves (says 71%, right 71%). It is in `TRAINED_SOURCES`; `everyday.LiveEveryday` runs it in the live demo; `open_sealed.py` judges it on the sealed everyday photos and fingerprints its weights. `everyday.TRY` says which version is in use.
- **Track C, vision-language model: tried once on 2026-12-25, does not pass, not used.** Everyday +0.014 (range -0.006 to +0.028, bar 0.04), road -0.005, against the map with our own model (`results/everyday_worth_C1.json`, `docs/vlm_trial.md`). Do not score it again. Another version is Alex's call.
- **Animated explainer (Alex's idea):** one road photo from Jamaica, step by step, with brackets only where the evidence maps show something. The page is `site/explainer/index.html` (pushed 2026-12-24 with Alex's yes; GitHub Pages is still off). `scripts/evidence.py` makes the evidence maps and `scripts/make_explainer.py` the page's data. The full cover test ran on 2026-12-24: hiding any square of the middle cost 23 to 59 points of certainty, no spot reliably more than another (the grey and blurred tests agree no better than chance on which), so the page marks none and says so.
- **Found on the way, not acted on:** the image models crop a photo to its middle square, so on a wide photo the outer parts are never seen (hiding them changed the answer by 0.3 points at most). Trying two or three crops per photo might help and needs no training; it would have to be judged like any other change.
- **Fresh install tested 2026-12-24** from a clean clone: setup, tests, download, sample, face finding and one model on 8 photos all work with `--extra priors --extra clues --extra train`.
- **Restarting:** every job skips what is finished. Run graphics card jobs through `scripts/gpu.py`; tickets left by dead jobs clear themselves.
- **Blur check:** `ask_vlm.py` now opens photos through `everyday.open_photo`. `fetch_yfcc.py` is on the test's exempt list: it blurs before saving, and only fingerprints test photos to leave out near-copies.

### 4d groundwork: what we may use to find objects (checked 2026-12-22)

- **Mapillary Vistas 2.0 has no bollard class.** It does have utility poles, poles, guard rails, street lights and about 24 lane-marking types (class list as published in MMSegmentation).
- **Its terms are not settled.** Mapillary offers a free research edition and a paid commercial one; the licence text itself could not be read (the page needs a browser). Meta's trained Mask2Former models, the Vistas ones included, are **CC BY-NC 4.0** (the repo's MODEL_ZOO.md), so non-commercial. Treat the dataset the same way until someone reads its terms.
- **Grounding DINO and OWLv2 are Apache-2.0** and find objects from a text description, so they can be asked for "bollard" with no dataset to license. How well they do on our small photos is untested.
- Open Images has street lights, traffic signs and fire hydrants, but no bollards or utility poles.
- Suggested: try Grounding DINO first, on about 200 road photos checked by eye; use Vistas only if road lines need it.

## Whole-photo views (Alex's go, evening of 2026-12-24)

- Every image model sees only the middle square of a photo. `docs/plan_views.md` has the test and its bar: three squares instead of one, scored once on the tune halves.
- **Scored once on 2026-12-24: it does not pass and is not used.** Everyday photos gained a lot (+0.130, range +0.060 to +0.194). Road photos gained +0.016, but the low end was -0.030 against a bar of -0.01. Do not score it again. Using it on everyday photos only would be a new version and is **Alex's call** (end of `docs/plan_views.md`).
- **Second version (Alex's go), scored once on 2026-12-25: it passes, and Alex switched it on the same day.** The whole photo only where the road-photo switch is under 0.1 (`docs/plan_views_everyday.md`, `results/views_everyday.json`). Everyday photos: right country 68.6% to 70.8%, typical miss 120 to 106 km, x blind 1,424 to 1,673. Road photos: 63.8% to 63.7%, one photo. Do not score it again.
- **How it is wired:** `FusionModel.whole` holds the cutoff and the extra weights; `reads_whole(g)` says which photos, and the caller must then give the three-square inputs (`views.whole_inputs`, or `live.py` for a new photo). `fuse.py`, `worth_maps.py`, `make_site.py`, `open_sealed.py` and `live.py` all do. `metrics["published"]` is the map in use; `switch: zero-shot` is the same on middle squares only.
- **To rebuild:** `view_candidates.py`, `view_candidates.py --half test`, `predict_everyday.py` for both sets, then `fuse.py`, `fuse.py --without drive_side`, `fuse.py --without everyday`, `confidence.py`, `make_site.py`, `worth_maps.py`, `open_sealed.py --rehearse`. One `fuse.py` needs about 5 GB; two at once ran out of memory while a game was open. On 2026-12-25 only `--without drive_side` was run afresh: the map with the everyday model was that morning's `--with everyday` run and `without_everyday/` is the map from before, both from the same code. The rehearsal recomputes a sample of all three.
- **Not tried:** the sealed-set path of `view_candidates.py --dataset` (it can only run at an opening).
- **The explainer** (`evidence.py`, `reveal.py`, `make_explainer.py`) still shows the map from before the everyday model and doesn't run that model. Its photo is a road photo, where the model has next to no weight.
- **Stale:** `results/with_poles/` was made before this change. Don't compare it with today's files (`judge_clue.py --clue poles`, `check_claims.py`) without rerunning `fuse.py --with poles`; `judge_views.py` belongs to the old map too.
- **SigLIP 2 was dropped** from the everyday model: PE alone did as well (57.7% against 57.8%). Only PE features are being finished (`M:/astrolabe/runs/everyday/embed_pe_loop.sh`), so the settings search and the training must use `encoders=[pe]`.
- `scripts/check_claims.py` recomputes the figures in the docs that had no saved source (`results/claims.json`). Still without one: the check by eye of 144 photos for faces, and the two quick checks in the driving-side model card (400 everyday photos, 200 turned photos).

## Explainer: every mark is a measured number (night of 2026-12-24)

Alex found the glow and the boxes "an afterthought" and liked the TouchDesigner blob-tracking look, as long as it conveys good information. So two views of `site/explainer` now draw only real results:
- **Each piece, judged alone** (`scripts/pieces.py`): 15 things found by Grounding DINO, and the part of the world StreetCLIP names for each cut-out. Lines join pieces of the same region. This is not what moved the answer, and the page says so.
- **Driving side** (`scripts/reveal.py`): the whole photo (97% sure), only the strongest 8% showing (96%), then that whole area, 24% of the photo, covered (near a coin toss). Then the globe and the bars show why it matters: the closest rivals (`rivals` in data.js) drive on the right and sink.

The hiding test (`scripts/evidence.py`) no longer has a step of its own. Alex rejected four drawings of it, because "nothing stood out" is not something a picture can say. One sentence on the last step keeps the finding.

For another photo: `evidence.py` (graphics card), then `reveal.py` and `pieces.py` (processor, one to two minutes each), then `make_explainer.py`. Alex's private phone copy is the artifact "How Astrolabe reads one photo"; it is the same files with `globe.js` beside `index.html`.

## Phase 5: live demo

**Version one built 2026-12-24 (Alex: "yes and then build"), on this computer only.** Plan and limits in `docs/plan_demo.md`. Start it with `uv run --extra demo --extra priors --extra clues --extra train python scripts/serve.py`, then open http://127.0.0.1:8770. It needs `data/` and the driving-side models in `M:/astrolabe/runs`. About 10 s a photo on the processor, about 24 s for a clearly everyday photo, longer when the PC is busy, and about 9 GB of memory. `scripts/check_live.py` compared 8 of the page's photos: same country in all, certainty within 0.02 on average and 0.06 at most. With the everyday model on, 18 test photos were compared the same way on 2026-12-25: same country in all. Not done: a public address, Docker, ONNX, text reading, the laptop.

### Outline from before

- **FastAPI** upload back end, packaged with **Docker**, running on the Surface laptop server (ONNX models, CPU only), with the safeguards already decided: faces blurred, coarse answers, nothing stored, rate limits.
- A free hosted demo (e.g. Gradio on Hugging Face Spaces) and GitHub Pages for the gallery, both only when Alex says so.
- Portfolio polish: README rewritten as a case study (problem, one striking image, headline results, what didn't work), a comparison table against published Im2GPS3k baselines, a "lessons learned" section (the switch that learned the test sets, the watermark leak, calibration), and a short write-up or video.
- Optional: one cloud platform (AWS, GCP or Azure) for hosting or model storage; Alex's call, as it needs his accounts and a little money.

## Open questions for Alex

- Phase 4: Alex said go 2026-12-21 and pointed to the faster, larger drives; big files go in `M:\astrolabe`. Alex also approved committing and pushing each finished Phase 4 step to `phase4-wip`.
- Decided 2026-12-22: "confident" means right at least 90% of the time and "fairly sure" 70%.
- Started 2026-12-22, overnight, with Alex's go: the blurred rerun, then the five driving-side models on a larger training set (`build_train_set.py --shards 60 --cap 7500`; the first 20 shards keep exactly the photos they had).
- Phase 3 merged into `main` 2026-12-11 (Alex approved).
- Decided 2026-12-11: a stronger text reader (a vision-language model) is **shelved until Phase 4**, which builds the same guard against a model "recognising" the place instead of reading. The text-clue plumbing is ready for it.
- Decided 2026-12-10: Phase 2 merged; thumbnails committed; **GitHub Pages waits** (do not publish until Alex says so, at the earliest after Phase 3). The overnight calls above stand unless Alex revisits them. Phase 3 decisions are listed in the Phase 3 section.

Laptop note: before more work there, `git checkout main && git pull`, then `uv sync --extra priors --extra clues` (its PyTorch stays the CPU build). Run `git status` there first: the half-finished StreetCLIP file and run logs from the laptop are superseded, but check nothing else is uncommitted.
