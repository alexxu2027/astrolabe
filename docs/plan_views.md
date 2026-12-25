# Plan: look at the whole photo, not only its middle

Written 2026-12-24, before any photo was scored this way. Alex said go.

## The idea

Every image model we use cuts a photo to its middle square before looking at it. On a sample of 800 tuning photos, nearly half lost more than a quarter of the picture. Hiding the sides of the explainer photo changed its answer by 0.3 points at most, because the models never saw them.

So each model also gets the squares at the two ends of the photo: left and right on a wide photo, top and bottom on a tall one. No training is needed.

## One version, fixed now

- **Three views:** the middle square and the two end squares, each as large as the photo allows. They count equally.
- **How they are joined:** a model's three answers are averaged as probabilities. This covers both PLONK models, the OSV-5M model, GeoCLIP and StreetCLIP's country guess. The driving side, the text clues, the road-photo switch and all map settings stay as they are.
- **A fair comparison:** three views give PLONK three times as many random draws, and more draws alone make a steadier map. So the comparison is today's middle square *with the same number of draws*, 768. Today's published setup, with 256, is reported next to it.
- **Weights** are fitted afresh for each side in the same way as the published ones, on both sets together, and always without the photo's photographer.

## The bar

Tune halves only, scored once:

1. On road photos or on everyday photos, a gain of at least 0.04 in the average log score. Its range must be above zero. As there are two chances to pass, the range is the wider one for two tries.
2. On the other kind, a low end no worse than -0.01.

If it passes, it goes to the test halves once, under the numbers of `docs/clue_rule.md`: gain at least 0.02 with the range above zero on the kind that passed, and the other kind not hurt by more than 0.01. If it fails, it is dropped. No other number of views or way of joining them is tried on these photos.

**A built-in check:** photos that are nearly square should gain about nothing. If they gain as much as wide ones, something other than the extra picture is at work.

**The cost if it is used:** each photo takes about three times as long.

## Result

**Scored once on 2026-12-24. It does not pass, so it is not used** (`results/views_worth.json`). Average gain in log score, with the range for two tries:

| Photos | Whole photo against the middle, same number of draws | Whole photo against today's setup | More draws alone |
|---|---|---|---|
| Road (1,000) | +0.016 (-0.030 to +0.062) | +0.041 (-0.009 to +0.092) | +0.025 (+0.006 to +0.046) |
| Everyday (1,499) | **+0.130 (+0.060 to +0.194)** | +0.177 (+0.088 to +0.253) | +0.047 (+0.017 to +0.077) |

- **Everyday photos clear their part of the bar easily.** The true place gets about 14% more probability on a typical photo.
- **Road photos fail the second part.** The average went up slightly, but the low end is -0.030 and the bar was -0.01. So harm to road photos can't be ruled out. That is not the same as harm having been found.
- **The bar was hard to meet with 1,000 road photos.** The range is about 0.05 wide on each side, so a true gain of the size measured here would usually fail too. That should have been worked out before the bar was set. It doesn't change the result.
- **The built-in check could not be made.** Only 3 road and 5 everyday photos are nearly square.
- **The middle view is not quite the published one.** This test crops before shrinking and the published run shrinks before cropping, about half a pixel apart. For the OSV-5M model that moves a typical everyday answer by 9% of its probability. On 24 photos, rerunning each way gave its recorded numbers exactly. All three versions here crop the same way, so the comparison is fair.

**What this leaves open, for Alex to decide:** using the whole photo only where the road-photo switch says it is an everyday photo, so road photos stay as they are. That idea comes from seeing this result, so it is a new version. It would need its own written plan, and only the untouched test halves could judge it.
