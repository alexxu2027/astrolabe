# Probability maps

Im2GPS3k everyday Flickr photos (2,997). Background: evenly over every cell on Earth. H3 resolution 3: 41,162 cells on Earth, about 12,393 km² each. Settings chosen on the tune half of the photos, scored on the other half. See `scripts/score_maps.py` for what each column means.

| Model | Bandwidth | Background | Log score | x blind | Top-1 cell | Top-10 cells | 50% region holds truth | 50% region size | 90% region holds truth | 90% region size | Best-cell miss |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PLONK (road) | 100 km | 0.1 | -5.80 | 125 | 16.9% | 42.1% | 52% | 297,442 km² | 84% | 5,862,095 km² | 433 km |
| PLONK (Flickr) | 50 km | 0.1 | -4.30 | 561 | 39.9% | 64.1% | 63% | 80,557 km² | 86% | 2,075,900 km² | 163 km |
| OSV-5M baseline | 50 km | 0.3 | -6.47 | 63 | 15.3% | 36.7% | 38% | 136,328 km² | 93% | 340,092,372 km² | 916 km |
| GeoCLIP | 25 km | 0.1 | -3.55 | 1,184 | 39.9% | 67.5% | 58% | 37,180 km² | 91% | 1,412,852 km² | 172 km |
