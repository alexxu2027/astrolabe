# Fusion (Phase 3c)

All sources' maps combined by a weighted log-pool (see `src/astrolabe/fusion.py`). One set of map settings and weights for both kinds of photo, chosen on the tune halves of both test sets (each counting equally); every number below is from the test halves. Land background. Right country uses real borders for the truth on both sets.

## Weights

| Source | Map setting | One system | Tuned on road photos only | Tuned on everyday photos only |
|---|---|---|---|---|
| PLONK (road) | 50 km, bg 0.3 | 0.29 | 0.39 | 0.06 |
| PLONK (Flickr) | 50 km, bg 0.3 | 0.33 | 0.06 | 0.51 |
| OSV-5M baseline | 50 km, bg 0.3 | 0.28 | 0.35 | 0.06 |
| GeoCLIP | 50 km, bg 0.1 | 0.30 | 0.05 | 0.58 |
| StreetCLIP countries | bg 0.03 | 0.43 | 0.69 | 0.19 |

## Road photos (OSV-5M)

| Map | x blind | Top-1 cell | Top-10 cells | Right country | 50% region holds truth | 50% region size | 90% region holds truth | 90% region size | Best-cell miss |
|---|---|---|---|---|---|---|---|---|---|
| PLONK (road) alone | 405 | 23.5% | 58.4% | 53.6% | 59% | 99,147 km² | 95% | 120,264,207 km² | 163 km |
| PLONK (Flickr) alone | 10 | 3.2% | 13.1% | 12.0% | 26% | 718,819 km² | 82% | 120,719,525 km² | 3,289 km |
| OSV-5M baseline alone | 214 | 29.6% | 56.7% | 52.4% | 49% | 49,574 km² | 91% | 120,191,928 km² | 173 km |
| GeoCLIP alone | 54 | 5.7% | 23.8% | 21.4% | 29% | 247,869 km² | 78% | 6,382,619 km² | 1,171 km |
| StreetCLIP countries alone | 185 | 5.0% | 26.9% | 34.9% | 44% | 489,541 km² | 88% | 3,575,506 km² | 872 km |
| **Fused (one system)** | 788 | 24.3% | 61.3% | 55.6% | 55% | 49,574 km² | 91% | 954,294 km² | 173 km |
| Fused, tuned on this set only | 1,109 | 30.5% | 65.0% | 61.4% | 56% | 37,180 km² | 89% | 489,541 km² | 115 km |

Without each source (weights refitted): x blind without PLONK (road) 584, without PLONK (Flickr) 808, without OSV-5M baseline 598, without GeoCLIP 861, without StreetCLIP countries 466 (all sources: 788).

When the fused map is confident about the country:

| Top country probability at least | Share of photos | Right country |
|---|---|---|
| 0% | 100.0% | 55.6% |
| 50% | 37.4% | 78.9% |
| 80% | 14.6% | 90.1% |
| 95% | 6.3% | 88.5% |

## Everyday photos (Im2GPS3k)

| Map | x blind | Top-1 cell | Top-10 cells | Right country | 50% region holds truth | 50% region size | 90% region holds truth | 90% region size | Best-cell miss |
|---|---|---|---|---|---|---|---|---|---|
| PLONK (road) alone | 146 | 18.2% | 44.5% | 56.3% | 54% | 328,426 km² | 93% | 120,461,101 km² | 433 km |
| PLONK (Flickr) alone | 616 | 39.9% | 64.1% | 63.5% | 71% | 161,115 km² | 95% | 120,287,526 km² | 163 km |
| OSV-5M baseline alone | 82 | 15.3% | 36.7% | 45.5% | 38% | 136,328 km² | 93% | 120,327,326 km² | 916 km |
| GeoCLIP alone | 1,109 | 38.9% | 65.0% | 66.6% | 64% | 74,361 km² | 93% | 2,305,179 km² | 158 km |
| StreetCLIP countries alone | 53 | 2.1% | 13.9% | 55.7% | 32% | 793,180 km² | 81% | 8,099,110 km² | 1,352 km |
| **Fused (one system)** | 1,224 | 36.2% | 64.9% | 66.1% | 59% | 49,574 km² | 89% | 371,803 km² | 144 km |
| Fused, tuned on this set only | 1,716 | 43.8% | 68.9% | 70.1% | 64% | 37,180 km² | 90% | 272,656 km² | 89 km |

Without each source (weights refitted): x blind without PLONK (road) 1,205, without PLONK (Flickr) 949, without OSV-5M baseline 1,219, without GeoCLIP 908, without StreetCLIP countries 1,171 (all sources: 1,224).

When the fused map is confident about the country:

| Top country probability at least | Share of photos | Right country |
|---|---|---|
| 0% | 100.0% | 66.1% |
| 50% | 61.9% | 87.8% |
| 80% | 38.8% | 96.0% |
| 95% | 22.7% | 99.1% |
