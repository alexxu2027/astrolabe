# Idea: look up the names in a photo on a map

Alex's idea of 2026-12-25: read the shop names and signs in a photo, find where they stand together on a map such as OpenStreetMap, then narrow it down with the road layout. On this PC the answer may be as precise as the evidence allows; what a public demo may show is a separate decision, not made yet.

**Status 2026-12-27: not in the map.** Version 1 stopped at step B. Version 2 passed A to C on new practice photos and missed step D, its one try on the tune photos (results at the end). No test half was used.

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

# Plan, step 1: look up single names

Written 2026-12-25, before any map data was downloaded or any name looked up. Alex said go on 2026-12-26.

## Map data

| Source | What it has | Download | Licence |
|---|---|---|---|
| **Overture Places** (chosen) | Shops, restaurants, hotels, sights and offices worldwide, with positions; its October 2026 summary says 88 million | about 13 GB (release 2026-12-16.0, or 2026-11-18.0 if that one has a problem) | CDLA Permissive 2.0 and Apache 2.0, by source |
| **GeoNames, full list** (chosen) | Towns, villages and landmarks, with names in other languages. Today we only have towns over 15,000 people | 0.6 GB | CC BY 4.0 |
| OpenStreetMap, US only | Street names, junctions, shops | 12.4 GB | ODbL; terms to be read before use |
| OpenStreetMap, world | The same | 97 GB | the same |
| Foursquare OS Places | Over 100 million places | needs an account and accepted terms | Apache 2.0 |

Overture already includes Foursquare records, and is ready to search with DuckDB, which we have. OpenStreetMap is left for step 2, where road layout needs it. Street names are left out of step 1: only about 2% of the US photos and hardly any others show one. Everything goes to `M:/astrolabe/names`, which has 478 GB free. **Names from a photo are only ever looked up on this PC.**

## How it works

1. **Read.** The model copies out the names, as in the count.
2. **Check the letters.** It reads the photo again in enlarged pieces. A name counts only if both readings agree, allowing a letter or two of difference in long names. This is meant to stop invented names such as a city that isn't in the photo.
3. **Look up.** Match the name, ignoring case and accents, against places and towns. Names of one short or everyday word need a full match.
4. **Turn it into a clue map.** For each hexagon: how common is this name among the places there? A name found everywhere gives a nearly flat map and changes nothing; a name found in one town points to it. A fixed share always stays spread over the whole world, because a shop may be missing from the data and a T-shirt can name a faraway place.
5. **Combine** with the present map like any other clue, and list the matching spots with their distance and reason.

## The steps, and when to stop

| Step | Photos | Goes on if |
|---|---|---|
| A. Does the letter check work? | Everyday practice photos (`val`), about 2,000 read twice; 60 names checked by eye | at least 90% of the kept names are really in the photo |
| B. Are the names in the data? | The same | at least 30% of the kept names have a match within 25 km of the true place, and at least three times as many as within 25 km of another photo's place in the same country |
| C. Settings (matching, the share spread over the world) | The same, split by photographer: one half to choose, the other to confirm | the confirming half gains too |
| D. Cheap check, once | Tune halves, both sets | the bar of `docs/plan_everyday.md`: everyday gain at least 0.04 with its range above zero, road low end no worse than -0.01 |
| E. Test halves, once | Test halves | the clue rule, and Alex's word |

The bar in D stays as it is, although only about 6% of the photos can gain. So a miss there can mean "too rare" and not "wrong"; the gain on the photos with a name is reported next to it. Also reported, without a bar: how often the right spot is on the list, and how often the first spot is within 1 km.

## What could spoil it

- **Age.** The photos are from 2004 to 2014 and the map data from 2026. Shops have closed since, so newer photos should do better than these.
- **Small practice photos.** They are at most 500 pixels wide, so less can be read than in the tune photos.
- **Few photos.** With about 6% of 1,499 everyday tune photos, some 90 photos by at most 99 photographers decide the result.

## Privacy

On this PC the list may show exact spots. A public demo keeps to areas unless Alex decides otherwise. Faces are blurred before anything is read, as always.

# Results of version 1 (2026-12-26): stopped at step B

Scripts: `fetch_names.py`, `build_names.py` (about 120 million names and places), `read_twice.py`, `judge_names.py`; code in `src/astrolabe/names.py`. The 2,000 practice photos gave 489 kept names on 230 photos.

| Step | Mark | Result | |
|---|---|---|---|
| A. Names really in the photo (60, by eye, by Claude) | at least 90% | None looked invented. One had its words in the wrong order; a few were too small on the shrunken copies to be sure of every letter | passes |
| B. Match within 25 km of the true place | at least 30% | **24%** (18% if only the full name counts) | **misses** |
| B. Against another photo's place in the same country | at least 3 times | **2.1 times** (2.6 times) | **misses** |

Steps C and D were not run, so the one try on the tune photos is still unused.

**Why it missed.** The second reading does its job, but the first one doesn't tell a shop's own sign from any other writing. Among the 60 are beer and cola brands, a shirt sponsor, slides from talks, a phone number and the slogans on a poster. By eye, only about a quarter to a third name something that stands there. Those often match to within a few hundred metres, among them hotels, a flower market and a research institute. 31% of all kept names are not in the list at all.

Smaller faults seen on the way:

- Names in Chinese and Japanese only match in full, because the rule for longer names needs a space. A station sign without the word for "station" is missed.
- A state or a country is one point in the list, so its name on a sign counts as far away.
- About four of the 60 photos look wrongly placed by their photographer, for example a parking meter marked Iowa City with a position in Spain. No clue can get those right.
- Age is not the main problem: the share near the true place is 21% for photos up to 2007 and 25% for 2012 to 2014.

**What a version 2 would change.** Ask about each name: is it the name of a place that stands here, or a product, poster, vehicle or clothing? Look up only the first kind, and repair the first two faults. It would be judged on *new* practice photos (about 11,000 in `val` are unused), with the same marks, because these 2,000 have now been looked at. A better filter also leaves fewer photos with a name, perhaps 3 to 5%, so step D stays hard to reach. Whether to do it is Alex's call.

# Version 2: fixed on 2026-12-27, before any new photo was read

Alex said yes on 2026-12-27. Everything below was chosen on the 2,000 photos of version 1.

1. **Sort.** For each name that both readings found, the model is asked what it is written on, with eight choices. Kept: a shop's or building's own sign, a sign naming the place, or a direction sign, if these together get at least half the probability. Against the eye check of version 1 (56 clear cases) this keeps 17 of the 19 real place names and drops 32 of the 37 others.
2. **Not too common.** Single everyday words ("Pizzas") and names found at more than 300 places are left out. That also leaves out big chains, which could still say something about the country.
3. **Match.** Single words need a full match; longer names, and Chinese, Japanese, Korean and Thai ones, may be the beginning of a listed name. A long name without a match is tried without its last words.
4. **States and countries** can count as their whole area in the map (a setting of step C). In step B they stay one point, so its marks mean the same as before.

On the old photos this gives 33% near the true place and 3.6 times the comparison rate, with wide ranges (23 to 42%, 2.4 to 5.8 times). About 40 versions of the matching rule were compared there, so these numbers flatter it.

**New photos:** 2,000 others from `val` (`names2`), none within 1 km of an old photo by the same photographer. 790 of their 1,255 photographers also have photos among the old ones, so the photos are new but the people mostly aren't. Same marks: 90%, 30%, 3 times. The comparison now uses 20 other photos instead of 10, to make it steadier.

## Results on the new photos (2026-12-27): A, B and C pass

The rule was committed before these photos were read, and wasn't changed afterwards. The readings gave 267 names on a place's sign, on 138 photos.

| Step | Mark | Result | |
|---|---|---|---|
| A. Names really in the photo (60, by eye, by Claude) | at least 90% | None looked invented. Two were misread ("Hörby" for Mörby, and one Chinese name) and two were cut off by a person standing in front: 93% if all four count as wrong | passes |
| B. Match within 25 km of the true place | at least 30% | **40%** (range 33 to 48%) of the 206 names that aren't too common | passes |
| B. Against another photo's place in the same country | at least 3 times | **3.6 times** (range 2.7 to 4.8, so the low end is under the mark) | passes |
| C. The confirming half gains | above zero | **+0.038** (range +0.017 to +0.059); half a gave +0.058, but 36 settings were compared there | passes |

55 of the 2,000 photos have a name near the true place, 38 of them within 1 km. The 60 names of step A come from fewer photos, because one sign often gives several names.

Settings for step D, in `results/names_settings.json`: 100 places added to every hexagon, 30% of a match goes to the hexagons around it, states count as an area, and 60% always says nothing. These are at the edge of what was tried, but all 36 settings gave nearly the same gain (+0.052 to +0.058).

Step C measures against our own everyday model alone, which knows less than today's full map. So step D can come out lower.

**Step D** (`scripts/worth_names.py`) was written before any score on the tune photos existed. The "first spot" is the listed one whose hexagon today's map and the names together like best.

## Step D (2026-12-27): misses the bar, so names stay out of the map

Scored once, with the settings above (`results/names_worth.json`).

| | Everyday (1,499) | Road (1,000) |
|---|---|---|
| Gain | **+0.010** (range -0.004 to +0.030); the bar is +0.04 with the range above zero | +0.006 (range -0.005 to +0.021); the low end is within the -0.01 allowed |
| Photos with a name that is in the list | 86, by 38 photographers | 14 |
| Gain on those photos | +0.17; 47 of 86 gained | +0.43; 7 of 14 gained |
| A listed spot within 25 km | 46 of 86 | 6 of 14 |
| Right spot listed (within 1 km) | 24 of 86 | 4 of 14 |
| First spot within 1 km | 12 of 86 | 3 of 14 |

**What it means.** Names are as common here as on the practice photos (6% of the everyday photos), and match near the true place about as often. But each one adds far less: +0.17 instead of the 0.7 that the bar needs. The likely reason, not tested, is that today's full map knows more than the everyday model used in step C, and already has many of these places right. It gives the names a lower weight too (0.31 to 0.46, against 0.64 to 0.73).

**What the score can't show.** The map's hexagons are tens of kilometres wide, so finding the exact spot inside the right hexagon earns nothing. As a list of exact spots, though, the first one is right for only 12 of 86 photos, too few to show as an answer without a further check.

Step E isn't run. The tune photos have now been used for this idea, so a changed version would need a new rule fixed on practice photos, and Alex's word for a second try.
