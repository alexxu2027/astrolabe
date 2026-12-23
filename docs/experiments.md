# Training experiments

Written before each run: what it tests, and what would count as an answer. Results are added whichever way they go.

All driving-side comparisons use the same 20,957 photos from the same ten countries, which none of these models trains on (`scripts/compare_drive_side.py`). Those ten have been looked at after every pass of the first model, so they show differences between models fairly, but they are no longer a fresh test of any one model. The sealed sets stay closed.

| Decided | Run | Question | What would answer it | Result |
|---|---|---|---|---|
| 2026-12-21 | `drive_side` | Can a network read the driving side in countries it never saw? | Clearly above 50% | 80.1% (77.8 to 82.3) |
| 2026-12-22 | `drive_side_no_mirror` | Is the mirror trick worth it? Same photos and settings, without mirroring in training. | The range of the difference stays below zero | **Yes.** 77.5% without it, against 80.1%: 2.7 points worse (1.8 to 3.5), and worse in all ten countries. One training run each, so the range covers the choice of countries, not luck in training. |
| 2026-12-22 | `drive_side_f0` to `f4` | Five models on about three times the photos, each skipping a fifth of all countries. They judge the clue (`clue_rule.md`). | Pooled accuracy near 80%, no group far below | **Mostly.** 77.2% over 197 countries (75.5 to 78.9): left-driving 75.5%, right-driving 79.0%. The surest quarter of answers is right 99.1% of the time. The five groups score 75% to 80% on 6,000 photos each. Some places stay near a coin toss, such as Afghanistan (49%) and Cambodia (56%). In the combined map the clue passed its rule (`clue_rule.md`). |
| 2026-12-22 | `drive_side_60` | Do three times the photos help? Same settings and number of steps as `drive_side`. | The range of the difference stays above zero | **No.** 80.3% against 80.1%: a gain of 0.1 points (-0.6 to +0.8), better in five of ten countries. With the same number of training steps, more photos of the same kind did not help. Longer training was not tried. |
| 2026-12-22 | `scene` | Can a network read climate, land cover, soil and distance to the sea in countries it never saw? | For each: better than always naming the commonest kind. Otherwise it only recognises countries. | **Land cover yes, climate unclear, soil and sea no** (6,000 photos, `results/scene.json`). Land cover: 52% right against 35% for the commonest kind (gain 10 to 24 points). Climate: 35% against 2%, which passes as written, but the commonest training climate is rare in these ten countries; against the commonest climate there (26%) the range runs from -13 to +29 points. Soil: 33% against 35%. Sea: no closer than one fixed guess. |

Settings are the same for every run in a comparison and are not tuned on the results. The last pass is always kept, never the best one.
