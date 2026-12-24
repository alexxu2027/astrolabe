# Plan: utility poles as a clue

Written 2026-12-23, before any pole model is trained or scored. **Alex approved the plan and the rule change on 2026-12-23.** The details below were fixed the same day, before any model was trained.

**Outcome, 2026-12-24: step 4 passed, step 5 failed, so the clue is not used.** The models do read poles, but the combined map gains nothing from them. Numbers in `docs/clue_rule.md`.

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

**The change, for this kind of clue only (decided 2026-12-23, before anything was trained or scored):** it is judged with models that never saw the photo's *photographer*, and it must also pass step 4. All other parts of the rule stay the same.

## Fixed before training

- **Which poles:** detector certainty 0.35 or more, at least 96 px tall in a photo 512 px high, at most three per photo. The first shard gives about 1,700 photos with such a pole, so six should give about 10,000.
- **Which countries:** those with at least 20 such photos. A model that trained on fewer than 5 cut-outs from a country says nothing about it, either way.
- **Off-pole cut-outs:** same size and height, moved to a random free spot that touches no box, doubtful ones included. They can show lamp posts and signs, which makes the test harder for the poles, not easier.
- **Training:** `conf/poles.yaml`, the same for both kinds, one version, the last epoch counts. No setting is chosen by looking at the answers.
- **Photographers:** a fixed hash of the name decides which of the five models never sees a person. It also decides which model answers a test photo, whether or not the person is in the training photos.
- **The bar for step 4** (`scripts/train_poles.py` checks it): on photos by photographers the model never saw, the pole models give the true country at least 10% more probability than the controls do (0.10 as a log), with the 95% range above zero. The range redraws whole countries and whole photographers. The pole models must also beat knowing nothing, again with the range above zero.
- **Reported next to it, not deciding:** the same comparison without the busiest photographer, who took about one photo in six.
- If step 4 fails, the clue is dropped and the test half is not used.

## What could go wrong

- **Few poles per country.** About 90 per country at best, and fewer from small countries. Neighbours with the same poles will be mixed up; that is fine for a map clue, and the score will show it.
- **Background in the cut-out.** Step 4 is there for this.
- **It may add nothing.** PLONK and the others already see the whole photo, poles included. Only step 5 answers that.
