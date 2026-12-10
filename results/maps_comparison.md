# Probability maps

H3 resolution 3: 41,162 cells on Earth, about 12,393 km² each. Settings chosen on the tune half (even image ids), scored on the test half (odd ids). See `scripts/score_maps.py` for what each column means.

| Model | Bandwidth | Background | Log score | x blind | Top-1 cell | Top-10 cells | 50% region holds truth | 50% region size | 90% region holds truth | 90% region size | Best-cell miss |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PLONK | 50 km | 0.1 | -4.77 | 348 | 23.5% | 58.4% | 49% | 61,967 km² | 83% | 1,214,557 km² | 163 km |
| OSV-5M baseline | 50 km | 0.3 | -5.57 | 157 | 29.6% | 56.7% | 49% | 49,574 km² | 91% | 340,092,372 km² | 173 km |
| GeoCLIP | 100 km | 0.1 | -6.52 | 60 | 6.2% | 20.9% | 40% | 532,918 km² | 89% | 14,264,843 km² | 1,181 km |
