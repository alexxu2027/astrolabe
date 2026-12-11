# Fusion (Phase 3c)

All sources' maps combined by a weighted log-pool (see `src/astrolabe/fusion.py`). One set of map settings for both kinds of photo. The weights either are one fixed set ("one system") or are blended per photo by a road-photo switch: weights = g x road recipe + (1 - g) x everyday recipe, where g is the switch's probability that the photo looks like a road photo. Everything is chosen on the tune halves of both test sets (each counting equally); every number below is from the test halves. Land background. Right country uses real borders for the truth on both sets.

Switch used: **zero-shot** (zero-shot: StreetCLIP similarity to road prompts minus everyday prompts, with 2 fitted numbers). The learned switch scores slightly higher here but, checked by eye, recognises the two test sets (camera, compression) rather than the scene, so it would misjudge real uploads; see HANDOFF.md. Tune-half log score: learned -3.351, zero-shot -3.361, constant -3.690, one system -3.690 (a constant switch must equal the one system).

## Weights

| Source | Map setting | One system | Road recipe | Everyday recipe | Tuned on road photos only | Tuned on everyday photos only |
|---|---|---|---|---|---|---|
| PLONK (road) | 50 km, bg 0.3 | 0.29 | 0.42 | 0.04 | 0.39 | 0.06 |
| PLONK (Flickr) | 50 km, bg 0.3 | 0.33 | 0.05 | 0.51 | 0.06 | 0.51 |
| OSV-5M baseline | 50 km, bg 0.3 | 0.28 | 0.36 | 0.05 | 0.35 | 0.06 |
| GeoCLIP | 50 km, bg 0.1 | 0.30 | 0.03 | 0.60 | 0.05 | 0.58 |
| StreetCLIP countries | bg 0.03 | 0.43 | 0.68 | 0.21 | 0.69 | 0.19 |
| Text: writing system | bg 0.1 | 0.00 | 0.16 | 0.23 | 0.14 | 0.24 |
| Text: language | bg 0.3 | 0.00 | 0.08 | 0.00 | 0.14 | 0.00 |
| Text: web endings and phone codes | bg 0.1 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Text: place names | 50 km, bg 0.5 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

## The switch on the test halves

| Switch | Road photos called road-like | Everyday photos called everyday | Mean g, road | Mean g, everyday |
|---|---|---|---|---|
| learned | 100.0% | 99.9% | 1.00 | 0.00 |
| zero-shot | 95.6% | 96.8% | 0.94 | 0.06 |

## Road photos (OSV-5M)

| Map | x blind | Top-1 cell | Top-10 cells | Right country | 50% region holds truth | 50% region size | 90% region holds truth | 90% region size | Best-cell miss |
|---|---|---|---|---|---|---|---|---|---|
| PLONK (road) alone | 405 | 23.5% | 58.4% | 53.6% | 59% | 99,147 km² | 95% | 120,264,207 km² | 163 km |
| PLONK (Flickr) alone | 10 | 3.2% | 13.1% | 12.0% | 26% | 718,819 km² | 82% | 120,719,525 km² | 3,289 km |
| OSV-5M baseline alone | 214 | 29.6% | 56.7% | 52.4% | 49% | 49,574 km² | 91% | 120,191,928 km² | 173 km |
| GeoCLIP alone | 54 | 5.7% | 23.8% | 21.4% | 29% | 247,869 km² | 78% | 6,382,619 km² | 1,171 km |
| StreetCLIP countries alone | 185 | 5.0% | 26.9% | 34.9% | 44% | 489,541 km² | 88% | 3,575,506 km² | 872 km |
| Fused, one system | 788 | 24.3% | 61.3% | 55.6% | 55% | 49,574 km² | 91% | 954,294 km² | 173 km |
| Fused with learned switch | 1,111 | 30.6% | 65.1% | 61.4% | 57% | 37,180 km² | 89% | 495,737 km² | 115 km |
| Fused with zero-shot switch (**used**) | 1,101 | 30.6% | 65.5% | 61.9% | 57% | 37,180 km² | 90% | 470,951 km² | 117 km |
| Fused with hard switch (all-or-nothing) | 1,090 | 31.0% | 65.0% | 61.8% | 56% | 37,180 km² | 89% | 421,377 km² | 116 km |
| Fused, tuned on this set only (ceiling) | 1,109 | 30.5% | 65.0% | 61.4% | 56% | 37,180 km² | 89% | 489,541 km² | 115 km |

Without each source (switched system, recipes refitted): x blind without PLONK (road) 809, without PLONK (Flickr) 1,102, without OSV-5M baseline 867, without GeoCLIP 1,096, without StreetCLIP countries 630, without Text: writing system 1,101, without Text: language 1,101, without all text clues 1,101 (all sources: 1,101).

When the switched fused map is confident about the country:

| Top country probability at least | Share of photos | Right country |
|---|---|---|
| 0% | 100.0% | 61.9% |
| 50% | 42.3% | 85.5% |
| 80% | 19.0% | 92.9% |
| 95% | 6.2% | 90.0% |

## Everyday photos (Im2GPS3k)

| Map | x blind | Top-1 cell | Top-10 cells | Right country | 50% region holds truth | 50% region size | 90% region holds truth | 90% region size | Best-cell miss |
|---|---|---|---|---|---|---|---|---|---|
| PLONK (road) alone | 146 | 18.2% | 44.5% | 56.3% | 54% | 328,426 km² | 93% | 120,461,101 km² | 433 km |
| PLONK (Flickr) alone | 616 | 39.9% | 64.1% | 63.5% | 71% | 161,115 km² | 95% | 120,287,526 km² | 163 km |
| OSV-5M baseline alone | 82 | 15.3% | 36.7% | 45.5% | 38% | 136,328 km² | 93% | 120,327,326 km² | 916 km |
| GeoCLIP alone | 1,109 | 38.9% | 65.0% | 66.6% | 64% | 74,361 km² | 93% | 2,305,179 km² | 158 km |
| StreetCLIP countries alone | 53 | 2.1% | 13.9% | 55.7% | 32% | 793,180 km² | 81% | 8,099,110 km² | 1,352 km |
| Fused, one system | 1,224 | 36.2% | 64.9% | 66.1% | 59% | 49,574 km² | 89% | 371,803 km² | 144 km |
| Fused with learned switch | 1,717 | 43.9% | 68.9% | 70.1% | 64% | 37,180 km² | 90% | 272,656 km² | 89 km |
| Fused with zero-shot switch (**used**) | 1,683 | 43.4% | 68.9% | 69.9% | 64% | 37,180 km² | 90% | 285,049 km² | 92 km |
| Fused with hard switch (all-or-nothing) | 1,672 | 43.6% | 68.7% | 70.1% | 64% | 37,180 km² | 89% | 272,656 km² | 90 km |
| Fused, tuned on this set only (ceiling) | 1,716 | 43.8% | 68.9% | 70.1% | 64% | 37,180 km² | 90% | 272,656 km² | 89 km |

Without each source (switched system, recipes refitted): x blind without PLONK (road) 1,665, without PLONK (Flickr) 1,277, without OSV-5M baseline 1,684, without GeoCLIP 1,124, without StreetCLIP countries 1,565, without Text: writing system 1,682, without Text: language 1,683, without all text clues 1,683 (all sources: 1,683).

When the switched fused map is confident about the country:

| Top country probability at least | Share of photos | Right country |
|---|---|---|
| 0% | 100.0% | 69.9% |
| 50% | 65.7% | 88.4% |
| 80% | 43.8% | 96.3% |
| 95% | 24.7% | 99.5% |

## Text clues (Phase 3d)

How often each clue fires (on all photos of each set, count in brackets) and, when it fires, how often it fits the truth: for writing system, language and web/phone, the true country is one where that text is common (at least 30% of people, from CLDR); for place names, the most populous matched town is in the true country.

| Clue | Road photos: fires | Road: fits truth | Everyday photos: fires | Everyday: fits truth |
|---|---|---|---|---|
| Text: writing system | 0.2% (4) | 75% | 0.6% (19) | 74% |
| Text: language | 0.0% (0) | n/a | 0.9% (28) | 82% |
| Text: web endings and phone codes | 0.0% (0) | n/a | 0.1% (2) | 0% |
| Text: place names | 0.1% (1) | 0% | 0.2% (7) | 57% |

Road photos where any text clue fired (0% of the test half): x blind 1,844 with text clues, 1,811 without.

Everyday photos where any text clue fired (2% of the test half): x blind 1,200 with text clues, 1,184 without.
