# Plan: our own model for everyday photos

Written 2026-12-24, before any photo was downloaded or any model scored. Alex chose this direction, said to begin and to use agents, and asked for care against overfitting and for proper backtests.

## Where we stand

On everyday photos the combined map names the right country 68.6% of the time, with a typical miss of 120 km. None of the clues we trained helps there. Road clues taught two lessons: check cheaply whether something *can* help before training, and expect the big models to know already what is plain to see.

So a new source has to know something the others don't: a newer image encoder, other training photos, or real reasoning about the scene.

## Three tracks

**A. Photos.** From YFCC100M (Flickr, 2004 to 2014, open archive on AWS).

- Only photos whose own licence is CC BY, CC BY-SA or public domain. The photographer, licence and link are kept for credit.
- A real position (Flickr accuracy 14 or better), and at most 5 photos per photographer in one hexagon, 50 in total. Countries capped so that no country is more than about 5%.
- Nobody whose photos are in Im2GPS3k, in either half. Near-copies of any test photo are removed as well.
- Faces are blurred before a photo is saved for training. No unblurred copy is kept.
- Split by photographer, once, by a fixed hash: 90% train, 5% `val` (for choices), 5% `dev` (looked at rarely, for the honest number).

**B. A model of our own.** In this order, stopping when a step doesn't pay:

1. Frozen features from a recent open encoder, with a simple head and with nearest neighbours in a gallery of training photos. Everyday and road training photos both count.
2. Fine-tuning the best encoder that fits an 8 GB card, only if step 1 shows promise.

**C. An open vision-language model that runs here**, asked where a photo was taken. No paid service, and no photo leaves this PC.

## How we keep it honest

- **Traps.** GeoCLIP and PLONK's Flickr model learned from this same archive. On `val` and `dev` they would look far too good, so those sets judge only *our* model against itself. Whether it helps the combined map is measured on the tune halves, never on `dev`.
- **Choices** (encoder, settings, number of passes, temperature) are made on `val`, not on the tune halves.
- **The cheap check:** `astrolabe.worth` adds a new source to today's map on the *tune* halves, with weights fitted without the photo's photographer. It refuses any other photo. Every version scored there is listed below, passes or not.
- **The test halves** are used once per source that passes, under `docs/clue_rule.md`. The sealed sets stay shut.
- **Backtest over time:** the model learns from photos up to 2014. Its score is also reported by year of the photo and on photographers it never saw, to show whether it holds up on newer pictures. The sealed phone photos, all from 2024 or later, are the final word.
- **A warning about size:** the everyday tune half has 1,499 photos but only 99 photographers. Its ranges are wide, and a small gain there means little.

## The bars, fixed now

1. **Cheap check, tune halves:** on the kind of photo it is meant for, a gain of at least 0.04 with the 95% range above zero, and on the other kind a low end no worse than -0.01. Sources in tracks B and C are meant for everyday photos. A source that also gains on road photos gets that reported, but it doesn't decide.
2. **Between versions:** the one that is best on `val` goes to the cheap check. At most three versions per track go there, and the range widens with each, as in the clue rule.
3. **Test halves, once:** the clue rule as it stands, with everyday photos as the target: gain at least 0.02, range above zero, and road photos not hurt by more than 0.01.
4. **Overfitting:** if the model does more than 10 points better in naming the country on training photos than on `val`, it is retrained with stronger limits before it goes further.

## Versions scored on the tune halves

| Date | Track | Version | Everyday gain (range) | Road gain (range) | Goes on? |
|---|---|---|---|---|---|
| 2026-12-25 | B | 1: PE features, head only (`conf/everyday.yaml`, `results/everyday_worth_B1.json`) | **+0.411 (+0.218 to +0.642)** | +0.129 (+0.057 to +0.193) | yes |
| 2026-12-25 | C | 1: Qwen3.5-9B, country question and 16 drawn places (`results/everyday_worth_C1.json`) | +0.014 (-0.006 to +0.028) | -0.005 (-0.011 to +0.001) | **no** |

**Track B, version 1 (2026-12-25).** Chosen on `val` from 37 settings on all 250,000 photos. On `dev`, scored once, it names the right country 61.5% of the time (61.3% on `val`, 63.5% on training photos), so it is not learning by heart. Compared with the map that already reads everyday photos whole, it gives the true place about 51% more probability on everyday photos.

Checked afterwards because the gain is so large:

- None of the 198 Im2GPS3k photographers is among the training photographers. The same check finds most people it should find, so it works.
- It is not a few photos: 73% of photos and 80% of photographers gain, the median photo gains 0.31, and without the best 5% of photos the average is still 0.25.
- It is not lookalikes: the gain is largest (about 0.55) on the photos least like anything in training, and smallest (0.25) on the most alike.
- **On road photos the gain leans on known photographers:** +0.166 on the 806 photos by people whose other photos it trained on, -0.029 on the other 194. No gain on roads should be claimed from this.
- Not ruled out: PE itself learned from a very large set of web photos, which may include some of these. That holds for the other image models too.

**On the test halves, scored once on 2026-12-25: it passes the clue rule** (`docs/clue_rule.md`, `results/` against `results/without_everyday/`). Everyday photos +0.383 (+0.172 to +0.650), so about 47% more probability on the true place; road photos +0.023 (+0.001 to +0.047), not hurt. A first run was stopped for low memory before it gave any score.

| Everyday test photos | Map before | With our model |
|---|---|---|
| Probability on the true hexagon, against an even spread | 1,673x | **2,453x** |
| True hexagon among the ten likeliest | 68.4% | **72.4%** |
| Area that should hold the truth 90% of the time | 260,000 km² (holds it 88%) | **211,000 km²** (holds it 89%) |
| Right country | 70.8% | 71.7% (73 newly right, 60 newly wrong) |
| Typical miss of the single best hexagon | 106 km | 109 km |

So the map gets clearly sharper in the right places, and 72% of the photos gain. **The first guess hardly changes:** the country difference, +0.9 points, could be chance (-1.9 to +5.4), and the typical miss is no better.

**Switched on 2026-12-25 (Alex's go).** The certainty was checked first, on the tune halves, with the curve fitted without the photo's photographer: on the everyday photos the map says 71% on average and is right 71% of the time, and "confident" answers are right 97% of the time. One curve is still enough, and it was refitted. On the test halves, "confident" is right 99% of the time on everyday photos and 94% on road photos (99% and 96% before).

The live demo runs the same model (`everyday.LiveEveryday`). On 16 tune photos it named the same top hexagon as the scored maps every time, and about 1% of the probability moved, because the processor rounds differently from the graphics card.

**Track C, version 1 (2026-12-25): it does not pass and is not used.** It was judged against the map that already has our own model in it. The gain on everyday photos is about a third of the bar of 0.04, and its range includes zero. Details in `docs/vlm_trial.md`.
