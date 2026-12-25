# Plan: the whole photo, only for everyday photos

Written 2026-12-24, before any photo was scored this way. Alex said go.

## Where the idea comes from

`docs/plan_views.md` tested three squares of a photo instead of its middle one, on every photo. Everyday photos gained a lot. Road photos could not be shown to be unharmed, so it failed and was dropped. This is a second version, and it was thought of *after seeing that result*. So the tune halves can't judge it, and the test halves will, once.

## One version, fixed now

- **Which photos:** those the road-photo switch gives less than 0.1, so clearly not road photos. That is 1,228 of the 1,498 everyday test photos and 15 of the 1,000 road ones. The cutoff was chosen from these counts alone, with no score looked at: it touches few road photos and still reaches most everyday ones.
- **What they get:** the three squares of `docs/plan_views.md`, joined in the same way: a plain average for both PLONK models, the OSV-5M model, GeoCLIP and StreetCLIP. The driving side, the text clues and all map settings stay as they are.
- **Every other photo keeps today's map, exactly.** Its weights don't change either.
- **Weights** for the switched photos are fitted afresh on the tune halves, both sets counting equally. The comparison gets its own weights in the same way.
- **The fair comparison** is again the middle square with the same number of PLONK draws, 768. Today's published setup is the second comparison.

## The bar

The numbers of `docs/clue_rule.md`, on the test halves, scored once. The range is the wider one for two tries, because this is the second version.

1. **Everyday photos:** against the fair comparison, a gain of at least 0.02 in the average log score with the range above zero. All 1,498 photos count, also the ones that don't change.
2. **Road photos:** a low end no worse than -0.01, against the fair comparison *and* against today.

If it fails, it is dropped, and no third version is tried on these photos.

**Can it pass?** Last time the road range was about 0.05 wide on each side with all 1,000 photos changing. With 15 changing it should be near 0.006, so harmless would now look harmless. That is an estimate from the number of photos, not a measurement.

**A check before scoring:** rebuilding today's map for the switched test photos has to give the log scores already saved.

**If it passes,** it still changes the published map, the certainty and the demo, so switching it on is Alex's call. A photo that uses it takes about three times as long.

## Result

Not run yet.
