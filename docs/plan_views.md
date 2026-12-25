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

Not run yet.
