# Handoff

Start here when picking the project back up.

## Where things stand (2026-12-09)

**Phase 0 is done.** The evaluation harness works end to end, and GeoCLIP has a baseline score.

### GeoCLIP baseline, on 2,000 country-balanced OSV-5M street images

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
- **torchvision has no Windows ARM wheel.** `pyproject.toml` drops it on Windows ARM only. GeoCLIP needs it just for its training dataloader, which is never imported. x64 machines (the 3050 PC) get it normally.
- Data lives in `data/` (gitignored): `data/osv5m/test.csv` (labels for all 210k test images) and `data/osv5m/images/test/00/` (shard 00, 50,000 images). The 2.25 GB zip is still there and can be deleted.
- Model weights download to the Hugging Face cache on first run (CLIP ViT-L/14, about 1.7 GB).

## How to rerun

```
uv sync
uv run python scripts/fetch_osv5m.py
uv run python scripts/make_sample.py
uv run python scripts/run_prior.py --prior geoclip     # ~1 hour on the laptop CPU
uv run pytest
```

## Decisions already made (see the research report in ~/reports)

- Portfolio project, public repo, street-level photos, explainable output.
- Image prior plus checked clues, fused on an H3 hexagon grid with a weighted log-pool, so each clue's effect is an exact number.
- VLM vendor: decided in Phase 4 by testing Gemini Flash vs Claude Haiku on the same ~200 images.
- StreetCLIP (non-commercial license) is allowed, but kept removable.
- Demo: a gallery on GitHub Pages plus uploads with safeguards (coarse answers, no faces, nothing stored, rate limits). The upload back end will run on the Surface Laptop server later.
- Refinement city: New York.
- Brick patterns and shadows are not dedicated detectors. Wall material goes in the Phase 4 VLM clue form. Shadows get a cheap "best case" experiment after fusion exists, using OSV-5M's `captured_at` timestamps.
- Commit and push after each phase.

## Phase 1, the prior bake-off: in progress (paused 2026-12-09)

Done, but not yet committed:

- PLONK, StreetCLIP and the OSV-5M baseline are all built behind the same `Prior` interface (`src/astrolabe/priors/`). All three install and run natively on the Windows ARM laptop.
- Country accuracy is added (`src/astrolabe/countries.py`). It labels each guess by its nearest OSV-5M test image, with the sample itself left out. It matches the true country 99.4% of the time when given the true location.
- `scripts/score.py` scores every predictions file and writes `results/comparison.md`.
- Runs are resumable. `scripts/run_prior.py` saves `results/<prior>_predictions.partial.csv` and the StreetCLIP feature cache (`data/cache/`) every 5 batches, and a rerun carries on from there.
- MIT license added (`LICENSE`).
- 15 tests pass.
- Smoke test on 16 images, median miss: PLONK 189 km, OSV-5M baseline 321 km, GeoCLIP 999 km, StreetCLIP 1,262 km. StreetCLIP only guesses country centres, so it is always coarse.

Where the full run stopped: Claude Code twice stopped the background run because the laptop was low on memory. StreetCLIP has 1,000 of 2,000 photos saved. PLONK and the OSV-5M baseline have not started.

To finish (about 4 to 5 hours on the laptop; close other apps first):

```
for p in streetclip plonk osv5m_baseline; do uv run python scripts/run_prior.py --prior $p --batch-size 8 >> data/run_$p.log 2>&1 || echo "FAILED $p"; done
uv run python scripts/score.py
```

Then:

1. Pick the default prior. PLONK is the expected winner.
2. Update the README phase table and this file.
3. Commit and push Phase 1. Leave out the `*.partial.csv` files.

If memory stops it again, there are two ways around it. One is to start Claude Code with `CLAUDE_CODE_DISABLE_BG_SHELL_PRESSURE_REAP=1` set. The other is to run the job on the 3050 PC.

After Phase 1, Phase 2 builds the H3 probability map and a static heatmap page.

## Open questions for Alex

- None right now. The license question is settled: MIT.
