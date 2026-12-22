# Probability maps

OSV-5M street photos (2,000, balanced by country). Background: over land (14,350 cells), with 2% of it over every cell. H3 resolution 3: 41,162 cells on Earth, about 12,393 km² each. Settings chosen on the tune half of the photos, scored on the other half. See `scripts/score_maps.py` for what each column means.

| Model | Bandwidth | Background | Log score | x blind | Top-1 cell | Top-10 cells | 50% region holds truth | 50% region size | 90% region holds truth | 90% region size | Best-cell miss |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PLONK (road) | 50 km | 0.1 | -4.60 | 413 | 24.4% | 59.8% | 51% | 61,967 km² | 82% | 1,127,803 km² | 152 km |
| PLONK (Flickr) | 100 km | 0.5 | -7.96 | 14 | 3.2% | 11.2% | 54% | 6,072,783 km² | 92% | 146,051,924 km² | 2,669 km |
| OSV-5M baseline | 100 km | 0.3 | -5.30 | 206 | 30.4% | 55.2% | 60% | 136,328 km² | 93% | 120,438,040 km² | 166 km |
| GeoCLIP | 100 km | 0.1 | -6.37 | 71 | 5.2% | 22.6% | 40% | 545,311 km² | 88% | 11,779,960 km² | 1,109 km |
