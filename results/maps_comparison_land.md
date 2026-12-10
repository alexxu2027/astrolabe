# Probability maps

OSV-5M street photos (2,000, balanced by country). Background: over land (14,350 cells), with 2% of it over every cell. H3 resolution 3: 41,162 cells on Earth, about 12,393 km² each. Settings chosen on the tune half of the photos, scored on the other half. See `scripts/score_maps.py` for what each column means.

| Model | Bandwidth | Background | Log score | x blind | Top-1 cell | Top-10 cells | 50% region holds truth | 50% region size | 90% region holds truth | 90% region size | Best-cell miss |
|---|---|---|---|---|---|---|---|---|---|---|---|
| PLONK (road) | 50 km | 0.1 | -4.60 | 414 | 23.5% | 58.4% | 49% | 61,967 km² | 83% | 1,164,983 km² | 163 km |
| PLONK (Flickr) | 100 km | 0.5 | -8.13 | 12 | 2.9% | 10.7% | 50% | 6,252,488 km² | 91% | 146,224,294 km² | 3,298 km |
| OSV-5M baseline | 50 km | 0.3 | -5.26 | 214 | 29.6% | 56.7% | 49% | 49,574 km² | 91% | 120,191,928 km² | 173 km |
| GeoCLIP | 100 km | 0.1 | -6.41 | 68 | 6.2% | 20.9% | 40% | 532,918 km² | 88% | 11,848,124 km² | 1,181 km |
