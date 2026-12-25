# Fusion (Phase 3c)

All sources' maps combined by a weighted log-pool (see `src/astrolabe/fusion.py`). One set of map settings for both kinds of photo. The weights either are one fixed set ("one system") or are blended per photo by a road-photo switch: weights = g x road recipe + (1 - g) x everyday recipe, where g is the switch's probability that the photo looks like a road photo. Everything is chosen on the tune halves of both test sets (each counting equally); every number below is from the test halves. Land background. Right country uses real borders for the truth on both sets.

**The published map** also reads clearly everyday photos (g under 0.1) as three squares instead of the middle one, with weights of their own (docs/plan_views_everyday.md): 15 of 1,000 road test photos and 1,228 of 1,498 everyday test photos. Every other row and comparison below uses the middle square only.

Switch used: **zero-shot** (zero-shot: StreetCLIP similarity to road prompts minus everyday prompts, with 2 fitted numbers). The learned switch scores slightly higher here but, checked by eye, recognises the two test sets (camera, compression) rather than the scene, so it would misjudge real uploads; see HANDOFF.md. Tune-half log score: learned -3.433, zero-shot -3.439, constant -3.745, one system -3.745 (a constant switch must equal the one system).

## Weights

| Source | Map setting | One system | Road recipe | Everyday recipe | Everyday recipe, whole photo | Tuned on road photos only | Tuned on everyday photos only |
|---|---|---|---|---|---|---|---|
| PLONK (road) | 50 km, bg 0.3 | 0.30 | 0.45 | 0.03 | 0.02 | 0.42 | 0.06 |
| PLONK (Flickr) | 50 km, bg 0.3 | 0.32 | 0.03 | 0.50 | 0.55 | 0.04 | 0.50 |
| OSV-5M baseline | 50 km, bg 0.3 | 0.26 | 0.32 | 0.07 | 0.06 | 0.31 | 0.08 |
| GeoCLIP | 50 km, bg 0.1 | 0.29 | 0.02 | 0.59 | 0.62 | 0.05 | 0.57 |
| StreetCLIP countries | bg 0.03 | 0.45 | 0.66 | 0.26 | 0.23 | 0.66 | 0.24 |
| Text: writing system | bg 0.1 | 0.00 | 0.08 | 0.09 | 0.09 | 0.17 | 0.17 |
| Text: language | bg 0.3 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Text: web endings and phone codes | bg 0.5 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Text: place names | 50 km, bg 0.5 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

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
| Fused, one system | 898 | 26.2% | 62.0% | 55.9% | 57% | 61,967 km² | 92% | 954,294 km² | 155 km |
| Fused with learned switch | 1,250 | 30.8% | 66.3% | 62.4% | 61% | 49,574 km² | 93% | 731,213 km² | 113 km |
| Fused with zero-shot switch | 1,248 | 31.2% | 66.6% | 62.4% | 60% | 49,574 km² | 93% | 681,639 km² | 114 km |
| Fused with hard switch (all-or-nothing) | 1,235 | 31.1% | 66.1% | 62.5% | 60% | 49,574 km² | 92% | 619,672 km² | 114 km |
| Fused, tuned on this set only (ceiling) | 1,249 | 30.6% | 66.4% | 62.4% | 61% | 49,574 km² | 93% | 749,803 km² | 113 km |
| **Published: zero-shot switch, everyday photos read whole** | 1,249 | 31.2% | 66.7% | 62.3% | 60% | 49,574 km² | 93% | 675,442 km² | 114 km |

Without each source (switched system on middle squares, recipes refitted): x blind without PLONK (road) 950, without PLONK (Flickr) 1,250, without OSV-5M baseline 936, without GeoCLIP 1,238, without StreetCLIP countries 688, without Text: writing system 1,248, without all text clues 1,248 (all sources: 1,248).

When the published map is confident about the country:

| Top country probability at least | Share of photos | Right country |
|---|---|---|
| 0% | 100.0% | 62.3% |
| 50% | 43.5% | 84.4% |
| 80% | 18.8% | 93.6% |
| 95% | 5.5% | 94.5% |

## Everyday photos (Im2GPS3k)

| Map | x blind | Top-1 cell | Top-10 cells | Right country | 50% region holds truth | 50% region size | 90% region holds truth | 90% region size | Best-cell miss |
|---|---|---|---|---|---|---|---|---|---|
| PLONK (road) alone | 136 | 18.9% | 44.1% | 56.3% | 51% | 309,836 km² | 92% | 120,459,363 km² | 376 km |
| PLONK (Flickr) alone | 559 | 37.3% | 62.0% | 64.3% | 69% | 173,508 km² | 95% | 120,301,125 km² | 163 km |
| OSV-5M baseline alone | 73 | 14.1% | 36.5% | 45.0% | 37% | 136,328 km² | 93% | 120,349,403 km² | 968 km |
| GeoCLIP alone | 1,010 | 35.7% | 64.6% | 65.1% | 61% | 74,361 km² | 94% | 2,193,638 km² | 172 km |
| StreetCLIP countries alone | 36 | 1.5% | 10.7% | 51.0% | 28% | 731,213 km² | 76% | 6,810,192 km² | 1,684 km |
| Fused, one system | 980 | 32.4% | 62.1% | 65.7% | 56% | 49,574 km² | 86% | 334,623 km² | 161 km |
| Fused with learned switch | 1,468 | 40.2% | 67.2% | 69.1% | 60% | 37,180 km² | 88% | 247,869 km² | 110 km |
| Fused with zero-shot switch | 1,421 | 39.1% | 67.0% | 68.6% | 60% | 37,180 km² | 89% | 285,049 km² | 119 km |
| Fused with hard switch (all-or-nothing) | 1,399 | 39.7% | 66.8% | 68.6% | 60% | 37,180 km² | 88% | 254,065 km² | 116 km |
| Fused, tuned on this set only (ceiling) | 1,482 | 40.3% | 67.6% | 69.4% | 60% | 37,180 km² | 88% | 235,475 km² | 110 km |
| **Published: zero-shot switch, everyday photos read whole** | 1,668 | 40.5% | 68.6% | 70.8% | 61% | 37,180 km² | 88% | 260,262 km² | 105 km |

Without each source (switched system on middle squares, recipes refitted): x blind without PLONK (road) 1,405, without PLONK (Flickr) 1,089, without OSV-5M baseline 1,420, without GeoCLIP 912, without StreetCLIP countries 1,387, without Text: writing system 1,421, without all text clues 1,421 (all sources: 1,421).

When the published map is confident about the country:

| Top country probability at least | Share of photos | Right country |
|---|---|---|
| 0% | 100.0% | 70.8% |
| 50% | 64.8% | 90.3% |
| 80% | 44.3% | 97.6% |
| 95% | 28.1% | 99.3% |

## Text clues (Phase 3d)

How often each clue fires (on all photos of each set, count in brackets) and, when it fires, how often it fits the truth: for writing system, language and web/phone, the true country is one where that text is common (at least 30% of people, from CLDR); for place names, the most populous matched town is in the true country.

| Clue | Road photos: fires | Road: fits truth | Everyday photos: fires | Everyday: fits truth |
|---|---|---|---|---|
| Text: writing system | 0.2% (4) | 75% | 0.6% (19) | 68% |
| Text: language | 0.0% (0) | n/a | 0.9% (26) | 81% |
| Text: web endings and phone codes | 0.0% (0) | n/a | 0.1% (2) | 0% |
| Text: place names | 0.1% (1) | 0% | 0.2% (7) | 57% |

Road photos where any text clue fired (0% of the test half): x blind 1,977 with text clues, 1,956 without.

Everyday photos where any text clue fired (2% of the test half): x blind 2,427 with text clues, 2,417 without.
