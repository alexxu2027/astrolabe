# When a new clue may stay

Written 2026-12-22, before any clue we trained was added to the fusion. The code is `src/astrolabe/keep.py`.

A clue is judged by comparing the fused map with and without it, on the same photos, with the weights fitted again each time on the tune halves only. The score is the log of the probability given to the true place.

**It stays only if all three hold on the test halves:**

1. On the photos it is meant for (road photos, for driving side), the average gain is at least 0.02. That means the true place gets about 2% more probability on a typical photo. Smaller gains aren't worth another model to run.
2. That gain is clearly more than chance: the 95% range stays above zero. The range comes from redrawing whole countries, because photos from one country rise and fall together.
3. It doesn't noticeably hurt the other kind of photo: the low end of its range there is no worse than -0.01.

**Rules around it:**

- Every version of a clue that is scored counts as a try and is listed below, including the ones that fail. Each further try widens the range, so trying many versions makes the test harder, not easier.
- A trained clue is judged with answers from models that never trained on the photo's country. The normal model's result is reported next to it, but doesn't decide.
- At the end of the phase, the sealed sets are opened once with everything that was kept. If a clue's gain there is zero or less, it is taken out, and that is reported.
- Changing this file after a clue has been scored has to be stated here, with the reason.

## Tries

| Date | Clue | Version | Road gain (range) | Everyday gain (range) | Kept? |
|---|---|---|---|---|---|
