# Plan: utility poles as a clue

Written 2026-12-23, before any pole model is trained or scored. **Steps 1 and 2 are under way. Steps 3 to 5 wait for Alex.**

## The idea

Pole material, crossarms, insulators and base paint differ between countries. The detector finds poles well enough (`docs/experiments.md`: 86% of boxes right, a pole in about a quarter of road photos). A small network then looks at the cut-out alone and says which countries it fits. Its answer becomes a map clue, only for photos with a pole.

## Steps

1. **Photos.** 40,388 training photos at full size (512 px high), at most 360 per country, faces blurred (`scripts/fetch_full_size.py`). None is within 1 km of a road test photo when it is used.
2. **Poles.** The same detector, wording and certainty as in the trial (`scripts/find_poles.py`). At the trial's rate that gives roughly 10,000 photos with a pole.
3. **Train** ConvNeXt-tiny on the cut-outs to name the country. Five models, each skipping a fifth of the *photographers*, so every photo is answered by a model that never saw its photographer.
4. **Check that it reads the pole.** Train the same network the same way on cut-outs of the same size and height from the same photos, moved sideways off the pole. Those show the same sky, trees and camera. The pole cut-outs must do clearly better, or the model is reading the background and the clue is dropped.
5. **Judge** on the test half, once, under `docs/clue_rule.md`.

## The problem with the current rule

The rule says a trained clue is judged by models that never trained on the photo's country. That works for driving side, which has two answers shared by many countries. It can't work here: a model that has never seen a country can't name it.

**Proposed change, for this kind of clue only, to be decided before anything is scored:** judge it with models that never saw the photo's *photographer*, and also require step 4. All other parts of the rule stay the same.

## What could go wrong

- **Few poles per country.** About 90 per country at best, and fewer from small countries. Neighbours with the same poles will be mixed up; that is fine for a map clue, and the score will show it.
- **Background in the cut-out.** Step 4 is there for this.
- **It may add nothing.** PLONK and the others already see the whole photo, poles included. Only step 5 answers that.
