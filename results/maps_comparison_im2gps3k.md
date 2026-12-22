# Probability maps

Im2GPS3k everyday Flickr photos (2,997). Background: evenly over every cell on Earth. H3 resolution 3: 41,162 cells on Earth, about 12,393 km² each. Settings chosen on the tune half of the photos, scored on the other half. See `scripts/score_maps.py` for what each column means.

| Model | Bandwidth | Background | Log score | x blind | Top-1 cell | Top-10 cells | 50% region holds truth | 50% region size | 90% region holds truth | 90% region size | Best-cell miss |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PLONK (road) | 100 km | 0.1 | -5.80 | 124 | 17.4% | 42.6% | 51% | 285,049 km² | 84% | 5,831,111 km² | 379 km |
| PLONK (Flickr) | 25 km | 0.3 | -4.43 | 492 | 37.8% | 63.7% | 65% | 99,147 km² | 93% | 340,092,372 km² | 167 km |
| OSV-5M baseline | 50 km | 0.3 | -6.60 | 56 | 14.1% | 36.5% | 37% | 136,328 km² | 93% | 340,092,372 km² | 968 km |
| GeoCLIP | 25 km | 0.1 | -3.69 | 1,031 | 36.5% | 67.2% | 55% | 37,180 km² | 91% | 1,338,491 km² | 195 km |
