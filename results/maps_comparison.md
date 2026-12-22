# Probability maps

OSV-5M street photos (2,000, balanced by country). Background: evenly over every cell on Earth. H3 resolution 3: 41,162 cells on Earth, about 12,393 km² each. Settings chosen on the tune half of the photos, scored on the other half. See `scripts/score_maps.py` for what each column means.

| Model | Bandwidth | Background | Log score | x blind | Top-1 cell | Top-10 cells | 50% region holds truth | 50% region size | 90% region holds truth | 90% region size | Best-cell miss |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PLONK (road) | 100 km | 0.1 | -4.84 | 326 | 24.3% | 59.5% | 62% | 123,934 km² | 86% | 2,429,113 km² | 146 km |
| PLONK (Flickr) | 100 km | 0.5 | -8.42 | 9 | 3.2% | 11.2% | 55% | 7,293,536 km² | 92% | 408,110,846 km² | 2,669 km |
| OSV-5M baseline | 100 km | 0.3 | -5.54 | 161 | 30.4% | 55.2% | 60% | 136,328 km² | 93% | 340,092,372 km² | 166 km |
| GeoCLIP | 100 km | 0.1 | -6.47 | 64 | 5.2% | 22.6% | 40% | 545,311 km² | 89% | 14,308,220 km² | 1,109 km |
