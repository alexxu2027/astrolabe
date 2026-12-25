# Idea: look up the names in a photo on a map

Alex's idea of 2026-12-25: read the shop names and signs in a photo, find where they stand together on a map such as OpenStreetMap, then narrow it down with the road layout. On this PC the answer may be as precise as the evidence allows; what a public demo may show is a separate decision, not made yet.

**Status: only counted, nothing built.** Tune photos only.

## Where today's map goes wrong (`scripts/where_wrong.py`)

| Best guess | 1,000 road photos | 1,499 everyday photos |
|---|---|---|
| Right country | 62.3% | 71.2% |
| Next-door country | 17.4% | 15.1% |
| Same continent, further away | 9.3% | 4.3% |
| Another continent | 11.0% | 9.4% |

When the country is wrong, the right one is second in 32% (road) and 40% (everyday) of cases. On the 338 everyday photos from the US (41 photographers), the country is right 88% of the time, but 36% land more than 500 km away; the true hexagon is among the ten likeliest for 70% and among the fifty likeliest for 87%. So a name would only have to be looked up in the likely areas.

## How many photos show a name (`scripts/read_names.py`, `scripts/count_names.py`)

Qwen3.5-9B copied out what it could read in 400 random photos of each set, at up to 1024 x 1024 pixels in all.

| Photos with | Road | Everyday |
|---|---|---|
| Any writing | 12% | 26% |
| A business, street or place name, as sorted by the model | 8% | 15% |
| Two or more businesses, as sorted by the model | 3% | 6% |

**Checked by eye (Claude, 36 of those photos, on shrunken copies):** most readings are right, but the sorting is generous. Car makes, drinks, stickers on aircraft and slogans count as businesses. Something that really stands at that spot and could be looked up was there in about 9 of 24 everyday and 4 of 12 road photos. That makes **roughly 6% of everyday and 3% of road photos**, with wide margins. Two or more real shops side by side: 1 of the 36.

The model also breaks the rule not to guess: it listed at least one city that is written nowhere in the photo. A place name it gives can't be trusted unless a second reading finds the letters.

## What follows

- The full idea, several shops plus road layout, can't be judged on these two sets: almost no photo shows it. It needs its own test set of town and suburb photos.
- A single name lookup could still pay off here, because one distinctive name can move a photo a long way. With 6% of the photos, each would have to gain about 0.7 in log score (twice the probability on the true place) to reach the bar of 0.04.
