# When a new clue may stay

Written 2026-12-22, before any clue we trained was added to the fusion. The code is `src/astrolabe/keep.py`.

A clue is judged by comparing the fused map with and without it, on the same photos, with the weights fitted again each time on the tune halves only. The score is the log of the probability given to the true place.

**It stays only if all three hold on the test halves:**

1. On the photos it is meant for (road photos, for driving side), the average gain is at least 0.02. That means the true place gets about 2% more probability on a typical photo. Smaller gains aren't worth another model to run.
2. That gain is clearly more than chance: the 95% range stays above zero. The range comes from redrawing whole countries, and then whole photographers, because their photos rise and fall together; it covers both.
3. It doesn't noticeably hurt the other kind of photo: the low end of its range there is no worse than -0.01.

**Rules around it:**

- Every version of a clue that is scored counts as a try and is listed below, including the ones that fail. Each further try widens the range, so trying many versions makes the test harder, not easier.
- A trained clue is judged with answers from models that never trained on the photo's country (a clue that names countries: see the change of 2026-12-23). The normal model's result is reported next to it, but doesn't decide.
- At the end of the phase, the sealed sets are opened once with everything that was kept. If a clue's gain there is zero or less, it is taken out, and that is reported. (Made exact on 2026-12-23, before any opening: the average gain on the larger sealed road set decides, as every clue so far is meant for road photos. The other two sets are reported next to it. `scripts/open_sealed.py` does this.)
- Changing this file after a clue has been scored has to be stated here, with the reason.

## Changes

- **2026-12-22, before any clue was scored on a test half.** The tune and test halves used to be split photo by photo, and 68% of the road test photos (96% of the everyday ones) shared a photographer with the tune half. Now each photographer is in one half only (`src/astrolabe/halves.py`), and the range also redraws photographers. The everyday set has only 198 photographers, so a range that ignored them would look surer than it is.
- **Seen before the change:** a reviewer ran the first driving-side model on the *old tune half* of the road photos and measured a gain of about +0.05 (range +0.03 to +0.08), on unblurred photos. It chose nothing and touched no test photo of the old split, but some of those photos are test photos now, so the first judged result isn't perfectly blind. The model judged later will be a different one (five folds, blurred photos).
- **2026-12-23, for clues that name countries, such as poles. Made before any such model was trained or scored; Alex approved it.** A model can't name a country it has never seen, so the "never trained on the photo's country" test would fail every such clue whatever it is worth. These are judged with models that never trained on the photo's *photographer* instead. In exchange they must first beat a control: the same network, trained the same way on cut-outs from beside the object. That bar is in `docs/plan_poles.md`. The three conditions above are unchanged, and driving side stays under the old test.
- **2026-12-25, for our own everyday-photo model, before it was scored on a test half.** Two choices. (1) It is meant for everyday photos, so conditions 1 and 2 are read on those and condition 3 on road photos, as `docs/plan_everyday.md` fixed on 2026-12-24. (2) Its weight in the road recipe is fixed at zero. On the road tune photos it helped only for photographers it had trained on (+0.166 on 806 photos, -0.029 on the other 194), so a weight fitted there would be too high for a new person's photo. It never saw a photographer of the everyday test set. The control asked of poles (cut-outs from beside the object) makes no sense for a model that reads the whole photo; its first hurdle was the cheap check on the tune halves. This paragraph was written by Claude; Alex approved the scoring, not these details one by one.

- **2026-12-25, when the everyday-photo model was switched on, before any opening.** On the sealed sets this clue is judged on the sealed everyday photos, not the road ones, because those are the photos it is meant for. The driving side is still judged on the sealed road photos. Written by Claude, as a consequence of the paragraph above; Alex can overrule it until the sets are opened.

## Tries

| Date | Clue | Version | Road gain (range) | Everyday gain (range) | Kept? |
|---|---|---|---|---|---|
| 2026-12-23 | drive_side | 1: five models, each skipping a fifth of countries | +0.069 (+0.035 to +0.103) | +0.002 (-0.001 to +0.005) | yes |
| 2026-12-24 | poles | 1: five models, each skipping a fifth of photographers | -0.000 (-0.000 to +0.000) | +0.000 (-0.000 to +0.000) | no |
| 2026-12-25 | everyday | 1: PE features, head only; no weight in the road recipe | +0.023 (+0.001 to +0.047) | +0.383 (+0.172 to +0.650) | yes |

*(Measured when it was switched on. Since 2026-12-25 everyday photos are read whole, so the same files now say 62.3% to 63.7% and other everyday numbers.)* **What the driving-side clue changed on the test halves** (`results/fusion_comparison.md` against `results/without_drive_side/`): right country on road photos 62.4% to 63.8%, typical miss 114 to 109 km, x blind 1,248 to 1,338. Everyday photos: right country 68.6% both ways, x blind 1,421 to 1,424.

**Switched on 2026-12-23** (Alex's go). It is now one of the sources in the published map, confidence and page. The published scores keep using, for each photo, the model that never trained on its country. A live photo has no known country, so it will get the average of the five models. That average was scored on 2026-12-24: 82% right (78 to 86%) on 2,678 photos from map areas no model saw; four of the five had seen the country, as with a real upload, so don't compare it with the scores for unseen countries (`results/drive_side_live.json`).

**The everyday-photo model was switched on on 2026-12-25** (Alex's go). Its try above compares `results/without_everyday/` with `results/`.

**Photographers** (`results/claims.json`): 965 of the 1,000 road test photos are by people whose other photos are in our training set. The gain is +0.056 on those and +0.423 on the other 35. That is no sign that the clue works by recognising photographers, but 35 photos are too few to measure it well.

**Poles passed their control and still added nothing (2026-12-24).** On training photos by photographers they never saw, the pole models gave the true country about 73% more probability than the off-pole controls (0.55 as a log, range 0.45 to 0.65; bar 0.10). Without the busiest photographer it is 0.60. But when the fusion fitted its weights on the tune halves, it gave poles a weight of 0 on road photos and 0.06 on everyday ones, so the map hardly changed. The clue is left out.

Checked afterwards, on the tune halves only, that this wasn't a mistake in the wiring: on road photos with a pole from a country the models can name, the answers are as good as in training (1.01 against 1.01, as a log). Two things limit the clue. Only 232 of the 1,000 road tune photos have a usable pole, and 97 of those are from countries the models can't name. The likely reason for the weight of 0 is that the whole-photo models already use what the poles show; that is an inference, not something measured. On everyday photos the answers were no better than knowing nothing, but only 46 had a pole. No second version was tried.
