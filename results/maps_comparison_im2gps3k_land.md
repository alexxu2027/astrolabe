# Probability maps

Im2GPS3k everyday Flickr photos (2,997). Background: over land (14,350 cells), with 2% of it over every cell. H3 resolution 3: 41,162 cells on Earth, about 12,393 km² each. Settings chosen on the tune half of the photos, scored on the other half. See `scripts/score_maps.py` for what each column means.

| Model | Bandwidth | Background | Log score | x blind | Top-1 cell | Top-10 cells | 50% region holds truth | 50% region size | 90% region holds truth | 90% region size | Best-cell miss |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PLONK (road) | 50 km | 0.3 | -5.64 | 146 | 18.2% | 44.5% | 54% | 328,426 km² | 93% | 120,461,101 km² | 433 km |
| PLONK (Flickr) | 25 km | 0.1 | -4.08 | 694 | 41.0% | 65.4% | 60% | 49,574 km² | 81% | 805,573 km² | 163 km |
| OSV-5M baseline | 50 km | 0.3 | -6.22 | 82 | 15.3% | 36.7% | 38% | 136,328 km² | 93% | 120,327,326 km² | 916 km |
| GeoCLIP | 25 km | 0.1 | -3.46 | 1,296 | 39.9% | 67.5% | 58% | 37,180 km² | 91% | 1,264,130 km² | 172 km |
