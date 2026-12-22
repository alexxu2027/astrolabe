# Probability maps

Im2GPS3k everyday Flickr photos (2,997). Background: over land (14,350 cells), with 2% of it over every cell. H3 resolution 3: 41,162 cells on Earth, about 12,393 km² each. Settings chosen on the tune half of the photos, scored on the other half. See `scripts/score_maps.py` for what each column means.

| Model | Bandwidth | Background | Log score | x blind | Top-1 cell | Top-10 cells | 50% region holds truth | 50% region size | 90% region holds truth | 90% region size | Best-cell miss |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PLONK (road) | 50 km | 0.3 | -5.71 | 136 | 18.9% | 44.1% | 51% | 309,836 km² | 92% | 120,459,363 km² | 376 km |
| PLONK (Flickr) | 25 km | 0.3 | -4.22 | 603 | 37.8% | 63.7% | 65% | 99,147 km² | 94% | 120,141,149 km² | 167 km |
| OSV-5M baseline | 50 km | 0.3 | -6.33 | 73 | 14.1% | 36.5% | 37% | 136,328 km² | 93% | 120,349,403 km² | 968 km |
| GeoCLIP | 25 km | 0.1 | -3.59 | 1,133 | 36.5% | 67.2% | 55% | 37,180 km² | 91% | 1,177,376 km² | 195 km |
