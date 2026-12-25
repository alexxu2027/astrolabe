# Fusion (Phase 3c)

All sources' maps combined by a weighted log-pool (see `src/astrolabe/fusion.py`). One set of map settings for both kinds of photo. The weights either are one fixed set ("one system") or are blended per photo by a road-photo switch: weights = g x road recipe + (1 - g) x everyday recipe, where g is the switch's probability that the photo looks like a road photo. Everything is chosen on the tune halves of both test sets (each counting equally); every number below is from the test halves. Land background. Right country uses real borders for the truth on both sets.

**The published map** also reads clearly everyday photos (g under 0.1) as three squares instead of the middle one, with weights of their own (docs/plan_views_everyday.md): 15 of 1,000 road test photos and 1,228 of 1,498 everyday test photos. Every other row and comparison below uses the middle square only.

Switch used: **zero-shot** (zero-shot: StreetCLIP similarity to road prompts minus everyday prompts, with 2 fitted numbers). The learned switch scores slightly higher here but, checked by eye, recognises the two test sets (camera, compression) rather than the scene, so it would misjudge real uploads; see HANDOFF.md. Tune-half log score: learned -3.134, zero-shot -3.116, constant -3.305, one system -3.305 (a constant switch must equal the one system).

## Weights

| Source | Map setting | One system | Road recipe | Everyday recipe | Everyday recipe, whole photo | Tuned on road photos only | Tuned on everyday photos only |
|---|---|---|---|---|---|---|---|
| PLONK (road) | 50 km, bg 0.3 | 0.20 | 0.44 | 0.00 | 0.00 | 0.32 | 0.02 |
| PLONK (Flickr) | 50 km, bg 0.3 | 0.21 | 0.04 | 0.32 | 0.38 | 0.00 | 0.33 |
| OSV-5M baseline | 50 km, bg 0.3 | 0.16 | 0.31 | 0.00 | 0.00 | 0.24 | 0.00 |
| GeoCLIP | 50 km, bg 0.1 | 0.10 | 0.03 | 0.24 | 0.27 | 0.00 | 0.25 |
| StreetCLIP countries | bg 0.03 | 0.25 | 0.65 | 0.04 | 0.04 | 0.52 | 0.04 |
| Text: writing system | bg 0.1 | 0.00 | 0.08 | 0.00 | 0.00 | 0.13 | 0.00 |
| Text: language | bg 0.3 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Text: web endings and phone codes | bg 0.5 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Text: place names | 50 km, bg 0.5 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Driving side (our model) | bg 0.001 | 0.98 | 1.17 | 0.15 | 0.10 | 1.12 | 0.00 |
| Everyday photos (our model) | bg its own | 0.50 | 0.00 | 0.73 | 0.68 | 0.27 | 0.69 |

## The switch on the test halves

| Switch | Road photos called road-like | Everyday photos called everyday | Mean g, road | Mean g, everyday |
|---|---|---|---|---|
| learned | 99.9% | 99.3% | 1.00 | 0.01 |
| zero-shot | 96.3% | 95.2% | 0.95 | 0.08 |

## Road photos (OSV-5M)

| Map | x blind | Top-1 cell | Top-10 cells | Right country | 50% region holds truth | 50% region size | 90% region holds truth | 90% region size | Best-cell miss |
|---|---|---|---|---|---|---|---|---|---|
| PLONK (road) alone | 407 | 24.4% | 59.8% | 54.8% | 60% | 99,147 km² | 94% | 120,239,596 km² | 152 km |
| PLONK (Flickr) alone | 12 | 3.4% | 13.6% | 13.5% | 28% | 718,819 km² | 84% | 120,682,607 km² | 2,629 km |
| OSV-5M baseline alone | 240 | 30.6% | 58.5% | 53.6% | 50% | 49,574 km² | 91% | 120,183,340 km² | 168 km |
| GeoCLIP alone | 57 | 4.8% | 25.6% | 22.4% | 32% | 247,869 km² | 78% | 6,487,963 km² | 1,156 km |
| StreetCLIP countries alone | 195 | 5.3% | 27.2% | 37.2% | 47% | 508,131 km² | 88% | 3,724,227 km² | 794 km |
| Fused, one system | 1,003 | 25.1% | 62.6% | 55.7% | 54% | 61,967 km² | 88% | 619,672 km² | 173 km |
| Fused with learned switch | 1,338 | 31.3% | 68.1% | 63.7% | 61% | 49,574 km² | 93% | 613,475 km² | 109 km |
| Fused with zero-shot switch | 1,367 | 32.0% | 68.1% | 63.6% | 61% | 49,574 km² | 93% | 563,901 km² | 108 km |
| Fused with hard switch (all-or-nothing) | 1,334 | 31.5% | 67.9% | 63.4% | 61% | 49,574 km² | 92% | 576,295 km² | 109 km |
| Fused, tuned on this set only (ceiling) | 1,447 | 30.5% | 68.1% | 63.3% | 60% | 49,574 km² | 93% | 582,491 km² | 120 km |
| **Published: zero-shot switch, everyday photos read whole** | 1,369 | 32.0% | 68.1% | 63.6% | 61% | 49,574 km² | 93% | 563,901 km² | 108 km |

Without each source (switched system on middle squares, recipes refitted): x blind without PLONK (road) 1,048, without PLONK (Flickr) 1,371, without OSV-5M baseline 1,039, without GeoCLIP 1,367, without StreetCLIP countries 809, without Text: writing system 1,367, without Driving side (our model) 1,276, without Everyday photos (our model) 1,338, without all text clues 1,367 (all sources: 1,367).

When the published map is confident about the country:

| Top country probability at least | Share of photos | Right country |
|---|---|---|
| 0% | 100.0% | 63.6% |
| 50% | 45.2% | 84.7% |
| 80% | 19.6% | 94.4% |
| 95% | 6.1% | 98.4% |

## Everyday photos (Im2GPS3k)

| Map | x blind | Top-1 cell | Top-10 cells | Right country | 50% region holds truth | 50% region size | 90% region holds truth | 90% region size | Best-cell miss |
|---|---|---|---|---|---|---|---|---|---|
| PLONK (road) alone | 136 | 18.9% | 44.1% | 56.3% | 51% | 309,836 km² | 92% | 120,459,363 km² | 376 km |
| PLONK (Flickr) alone | 559 | 37.3% | 62.0% | 64.3% | 69% | 173,508 km² | 95% | 120,301,125 km² | 163 km |
| OSV-5M baseline alone | 73 | 14.1% | 36.5% | 45.0% | 37% | 136,328 km² | 93% | 120,349,403 km² | 968 km |
| GeoCLIP alone | 1,010 | 35.7% | 64.6% | 65.1% | 61% | 74,361 km² | 94% | 2,193,638 km² | 172 km |
| StreetCLIP countries alone | 36 | 1.5% | 10.7% | 51.0% | 28% | 731,213 km² | 76% | 6,810,192 km² | 1,684 km |
| Fused, one system | 1,838 | 38.1% | 69.0% | 68.4% | 64% | 49,574 km² | 91% | 322,229 km² | 131 km |
| Fused with learned switch | 2,471 | 40.7% | 72.9% | 71.6% | 63% | 37,180 km² | 90% | 210,688 km² | 112 km |
| Fused with zero-shot switch | 2,351 | 40.2% | 72.0% | 70.8% | 61% | 37,180 km² | 90% | 223,082 km² | 118 km |
| Fused with hard switch (all-or-nothing) | 2,282 | 39.8% | 72.0% | 71.0% | 61% | 37,180 km² | 89% | 210,688 km² | 119 km |
| Fused, tuned on this set only (ceiling) | 2,504 | 40.9% | 73.4% | 71.6% | 62% | 37,180 km² | 90% | 198,295 km² | 110 km |
| **Published: zero-shot switch, everyday photos read whole** | 2,453 | 41.6% | 72.4% | 71.7% | 63% | 37,180 km² | 89% | 210,688 km² | 109 km |

Without each source (switched system on middle squares, recipes refitted): x blind without PLONK (road) 2,338, without PLONK (Flickr) 2,069, without OSV-5M baseline 2,357, without GeoCLIP 2,087, without StreetCLIP countries 2,340, without Text: writing system 2,351, without Driving side (our model) 2,347, without Everyday photos (our model) 1,424, without all text clues 2,351 (all sources: 2,351).

When the published map is confident about the country:

| Top country probability at least | Share of photos | Right country |
|---|---|---|
| 0% | 100.0% | 71.7% |
| 50% | 64.8% | 91.9% |
| 80% | 44.9% | 98.2% |
| 95% | 28.6% | 99.5% |

## Text clues (Phase 3d)

How often each clue fires (on all photos of each set, count in brackets) and, when it fires, how often it fits the truth: for writing system, language and web/phone, the true country is one where that text is common (at least 30% of people, from CLDR); for place names, the most populous matched town is in the true country.

| Clue | Road photos: fires | Road: fits truth | Everyday photos: fires | Everyday: fits truth |
|---|---|---|---|---|
| Text: writing system | 0.2% (4) | 75% | 0.6% (19) | 68% |
| Text: language | 0.0% (0) | n/a | 0.9% (26) | 81% |
| Text: web endings and phone codes | 0.0% (0) | n/a | 0.1% (2) | 0% |
| Text: place names | 0.1% (1) | 0% | 0.2% (7) | 57% |

Road photos where any text clue fired (0% of the test half): x blind 2,040 with text clues, 2,023 without.

Everyday photos where any text clue fired (2% of the test half): x blind 3,201 with text clues, 3,199 without.
