# Plan: our own road-line reader

Written 2026-12-23. Alex said yes to building it, after poles. **Stopped on 2026-12-24, before any training: even labels made by eye add nothing to the map (see the end).** The colour table is built; no model is. The ready-made readers missed the bar twice on yellow (`docs/experiments.md`).

## The idea

Train as we did for driving side: a photo's label is what its country normally paints, not what someone saw in it. The model gets a road photo and answers two questions: is the centre line yellow or white, and is the edge line yellow or white?

## The hard part: the list of colours

A first search on 2026-12-23 found no single official list by country. What there is:

- National road codes. Reliable, but one country at a time.
- The Vienna Convention on Road Signs and Signals allows both white and yellow, so belonging to it settles nothing.
- Player guides cover many countries, but they disagree on some and give no sources.

So:

1. Make a table with, per country, the usual centre colour, the usual edge colour, the source, and "mixed" or "unknown" where that is the honest answer.
2. Train only on countries backed by a road code or by two independent sources that agree. Mixed and unknown countries are left out of training, and the clue stays neutral about them.
3. The table comes from sources, never from our 400 labelled photos or from the test sets. The 400 labels then check it: where they disagree with the table often, the table's entry goes to "mixed" *before* training, and that is noted.

## The table (built 2026-12-23)

`scripts/build_line_colours.py` writes `src/astrolabe/line_colours.csv` from its sources by a fixed rule: a colour is known if a road manual states it or two sources agree.

| | Yellow | White | Mixed | One source only | Unknown |
|---|---|---|---|---|---|
| Centre line | 16 | 55 | 39 | 77 | 3 |
| Edge line | 5 | 4 | 30 | 86 | 65 |

- **Centre lines can go ahead.** The 16 yellow ones include Canada, the US, Colombia, Ecuador, Norway and Thailand.
- **Edge lines can't, by this rule.** Only one source covers most countries. Yellow edges are a strong sign of southern Africa, Ireland or Israel, so they are worth more sources, but the first model answers only the centre-line question.
- "Two sources" is weaker than it sounds: one is a players' site and the other one Wikipedia editor's map, and both may come from looking at the same street photos.
- Uruguay's own manual shows why "mixed" matters: white where overtaking is allowed, yellow where it is banned.

## The danger

"This looks like the USA, so yellow" gives the right answer without looking at the road. The mirror trick doesn't help, because a flipped yellow line is still yellow. Instead:

- Five models, each skipping a fifth of the countries, judged on the countries they skipped. That is the normal clue rule; no exception is needed.
- Half the training photos have yellow and white swapped by recolouring, and their labels swapped too, *if* a quick trial shows the recolouring looks real. If it doesn't, this is dropped and said so.

## The bar

The same as for the ready-made readers, on the 400 labelled photos: when it names a colour, right at least 80% of the time for yellow and for white, and right answers in at least 15% of photos. The 400 have now been used for two tries, so their score is a check, not proof. The proof is the clue rule on the test half.

One weakness: point 3 uses the 400 labels to correct the table, so they are not fully independent of the model. If more than a few entries change that way, 200 new photos get labelled for the final check.

## First: is it worth building? (2026-12-24, written before looking at any of these photos)

Poles were read well and still added nothing to the map, so this question now comes before any training. Alex said go.

- **What:** the line colour in 400 random road photos from the *tune* half, labelled by eye (by Claude, without seeing the country), stands in for a very good reader. `scripts/road_line_worth.py` works out how much the map would gain from it. The test half and the sealed sets are not touched.
- **The clue:** how often each group of countries shows yellow comes from the 400 earlier labelled photos, not from these. The clue's weight is fitted without the photo's photographer.
- **The bar, for centre lines, averaged over all 400 photos, those without a line included:**
  - gain of 0.04 or more, with the 95% range above zero: build the reader. That is twice what the clue rule asks, because a trained reader will make more mistakes than these labels.
  - gain under 0.02: stop, and drop the clue.
  - anything else: Alex decides.
- **A check on the method:** the same shortcut is run on driving side, where the real gain is known. If the two are far apart, the result doesn't count.
- **Reported, not deciding:** centre and edge lines together.

**Result, 2026-12-24: stop.** With the colours read by eye, the map gains 0.0005 on average (range -0.010 to +0.010), so even the top of the range is under the 0.02 needed. 164 of the 400 photos showed a clear centre line, 27 of them yellow. On those 164 the gain is 0.001. Centre and edge lines together give 0.003 (-0.009 to +0.016). Numbers in `results/road_line_worth.json`.

- **The method holds up.** On driving side the shortcut gives 0.088 where the real fusion gives 0.071 on the same tune photos, so it leans towards being generous.
- **What it doesn't rule out:** a table with exact colours per country, or line *patterns* (dashes, double lines, both colours together). This tested yellow against white, with the table we have. The labels were made by Claude, not a person.
