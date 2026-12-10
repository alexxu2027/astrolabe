# Handoff

Start here when picking the project back up.

## Where things stand (2026-12-10)

**Phase 1 is done.** All four image models have been run on the same 2,000 photos. PLONK is the default (Alex confirmed 2026-12-10), and Phase 1 is merged into `main`.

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
- Desktop (RTX 3050, 8 GB): `pyproject.toml` gives Windows x64 the CUDA 13.2 build of PyTorch 2.15 (`+cu132`), the only CUDA build of 2.15 for Windows. Before this fix every machine got the CPU build, so the 3050 sat idle. Check with `uv run python -c "import torch; print(torch.cuda.is_available())"`. Repo lives at `C:\Users\Alex Xu\code\astrolabe` there.
- **torchvision has no Windows ARM wheel.** `pyproject.toml` drops it on Windows ARM only. GeoCLIP needs it just for its training dataloader, which is never imported. x64 machines get it from the same PyTorch index as torch.
- Data lives in `data/` (gitignored): `data/osv5m/test.csv` (labels for all 210k test images) and `data/osv5m/images/test/00/` (shard 00, 50,000 images). The 2.25 GB zip is still there and can be deleted.
- Model weights download to the Hugging Face cache on first run (CLIP ViT-L/14, about 1.7 GB).

## How to rerun

```
uv sync --extra priors
uv run python scripts/fetch_osv5m.py
uv run python scripts/fetch_osv5m_baseline.py
uv run python scripts/make_sample.py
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

## Next: Phase 2

Build the H3 probability map from the default prior and a static heatmap page. Note: GeoCLIP keeps only its top 100 of 100,000 gallery points and the OSV-5M baseline its top 20 cells; the heatmap will likely want more of the spread (a one-number change in each prior).

## Open questions for Alex

- None right now.

Laptop note: before more work there, `git checkout main && git pull`, then `uv sync --extra priors` (its PyTorch stays the CPU build). Run `git status` there first: the half-finished StreetCLIP file and run logs from the laptop are superseded, but check nothing else is uncommitted.
