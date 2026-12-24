# Model card: driving side

Says whether traffic in a street photo keeps left or right. Built for Astrolabe as one clue among several, and part of the combined map since 2026-12-23. The numbers below are for the first model. The map uses five later ones, trained the same way on about three times the photos, each skipping a fifth of the countries (77.2% over 197 countries, `results/drive_side_folds.json`).

- **Network:** ConvNeXt-Tiny (`timm/convnext_tiny.in12k`, Apache-2.0), fine-tuned in PyTorch (`scripts/train_drive_side.py`, settings in `conf/drive_side.yaml`). 4 passes of 150,000 draws, about 80 minutes on an RTX 3050.
- **Training photos:** 186,548 OSV-5M photos (CC BY-SA 4.0) from 200 countries, faces blurred. OSV-5M's own driving-side column is wrong for eight places and was replaced (`src/astrolabe/driving.py`, checked against Wikidata).
- **Against learning countries instead of traffic:** half the photos are mirrored with the label swapped, left and right countries are drawn equally often, and ten countries were never trained on. The final pass was kept; none was picked by its score. Trained the same way but without mirroring, a second model scored 2.7 points lower on the held-out countries (range 1.8 to 3.5) and lower in all ten; both answer each photo together with its mirror image (`results/drive_side_compare.json`).

**More training photos:** a second model with about three times the photos and the same number of steps scored 80.3% against 80.1%, a difference well within chance (`docs/experiments.md`).

**For a live photo** the five models are averaged: 82% right (78 to 86%) on 2,678 photos from map areas no model saw; four of the five had seen the country, as with a real upload, so don't compare it with the scores for unseen countries (`results/drive_side_live.json`).

## Results on 20,957 photos from the ten unseen countries

Accuracy is averaged over countries, then over the two sides, so guessing scores 50%.

| | Accuracy | 95% range |
|---|---|---|
| All photos | **80.1%** | 77.8% to 82.3% |
| Bottom strip hidden (where dashcams print text) | 79.2% | 76.4% to 81.8% |

New Zealand 88%, Thailand 87%, Philippines 82%, Britain 81%, Sri Lanka 81%, Portugal 79%, Norway 77%, Mexico 77%, South Korea 76%, South Africa 75%.

Many photos show no usable road, so confidence matters: the surest half of its answers are right 95.9% of the time, the surest quarter 98.9% (plain share of photos).

**Where it looks:** 80% of the heat (Grad-CAM, 600 photos) falls in the bottom three of seven rows, strongest in the centre, where the road usually is. Hiding the fifth of the photo the heatmap marks cuts the evidence about ten times as much as hiding the same shape elsewhere (2.42 against 0.22).

## Limits

- **Signs of overfitting:** accuracy on training photos rose from about 74% to 83% while unseen countries levelled off near 80% after the second pass. More passes would not help.
- The ten countries' scores were printed after every pass. No choice was made from them, but they are no longer a fresh test.
- This model's confidence is not calibrated (the five in the map are, with one temperature), and it still answers when no road is visible.
- Some sure mistakes are on wide or one-way roads, or where a parked or overtaking vehicle is on the unusual side.
- **Close to guessing on everyday photos:** 53% right on 400 of them, in a reviewer's quick check on 2026-12-22 that hasn't been repeated. A quarter of those photos are upright, a shape it hardly saw in training. The page never mentions driving side for them (`why.py`), and the map gives the clue little weight there.
- **Photos stored on their side or upside down:** 52 to 57% right against 74% upright (200 photos from the unseen countries, turned on purpose). Its certainty drops too, from 83% to about 60% on average.
