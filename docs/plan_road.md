# Plan: our own model for road photos

Written 2026-12-29, before any new photo was read or any new model trained. Alex asked for the plan; nothing in it has started.

## The idea

Our everyday-photo model clearly improved the map for everyday photos. Build its road twin: the same frozen image encoder (PE) and the same small trained part on top, but taught mainly with road photos.

The everyday model saw only 35,580 road photos in training. **We already have 649,876 on M:**, by 12,089 photographers in 218 countries, with faces blurred (320 pixels on the short side). So training needs no download.

## What speaks for it, and against it

- **For: more photos helped a lot last time.** With seven times the everyday photos, the everyday model stopped learning by heart. The road photos in its training were few, and an early road-only try was still 10 to 21 points better on photos it had learned from.
- **Against: two of our models already know these photos.** PLONK and the OSV-5M baseline learned from the full road collection of 4.9 million. The everyday model had something new to say about everyday photos; here less may be left to add.
- **Against: the first sign is poor.** On the road tune photos the everyday model gained +0.166 on 806 photos by people it had trained on, and -0.029 on the 194 by people it hadn't.
- **For: it already does fairly well on its own.** On `val`, so for people it never trained on, the everyday model names the right country in 57% of road photos (range 48% to 65%), with a typical miss of 195 km.
- **For: our road test flatters the models we have.** 98% of its photos are by people whose other photos PLONK learned from. PLONK named the right country 68% of the time for the busiest of them and 7% for people it had never seen (only 45 photos, perhaps in harder places). A real user is always someone it has never seen.

**My guess:** somewhat less likely than not to pass step C. The first two steps are cheap and should show it early.

## How we keep it honest

- **Never judged on a photographer it knows.** Five models are trained, each without a fifth of the photographers. Every tune or test photo is answered by a model that never saw its photographer, as was done for poles. A live photo would get the average of the five.
- Leaving out all tune and test photographers instead would cost 57% of the photos and over 80% of them in 85 countries, so that isn't done.
- **All choices on `val`**, the same 5% of photographers as before. `dev` once, for the finished version.
- **A new set of strangers.** The road collection's own test part holds 422 photos by 239 people in 81 countries whom no road model has seen, and who are in none of our sets, sealed ones included. At most 5 a person leaves 393. This is the fairest look we can get at how road photos by real users would do.
- The weight in the everyday recipe is fixed at zero, so everyday photos can't change.
- The sealed sets stay shut.

## The steps, and when to stop

| Step | What | Goes on if |
|---|---|---|
| A1. Small photos | The 40,388 road photos we have in both sizes, read again at 320 pixels | the log score on road `val` is at most 0.05 worse than with the large ones; otherwise stop and ask Alex about downloading large ones |
| A2. Do more photos help? | About 110,000 more photos, same settings | the log score on the same road `val` photos is at least 0.10 better than the everyday model's (-3.375) |
| B. Full collection | Read the rest, choose settings on `val` | on training photos it is at most 10 points better in naming the country than on `val` |
| C. Cheap check | The five models on the tune halves, against today's map | road gain at least 0.04 with its range above zero |
| D. The two final looks, once each, together | The road test half under `docs/clue_rule.md`, and the strangers | test half: gain at least 0.02 and range above zero. Strangers: the average gain is above zero |
| E. Switch it on | Certainty checked again first | Alex's word |

- The settings that matter most: how many photos one person or one country may give, the share of everyday photos mixed in, and the size of the map cells.
- **At most two versions go to step C.** The everyday model was scored on these road tune photos once already, so version 1 here counts as the second try and its range is widened for that.
- In step D the weights come from the tune halves and aren't fitted on the strangers. With so few of them the range will be wide, so their average only has to be above zero; the range is reported.
- A gain of 0.04 in words: the true place gets about 4% more probability on a typical photo.

## What it needs

| | |
|---|---|
| Download | None for A to C. For D, the other four parts of the road collection's test photos, about 9 GB, from Hugging Face (`osv5m/osv5m`, CC BY-SA 4.0). Only the strangers' photos are kept |
| Graphics card | About 27 photos a second: 25 minutes for A1, a bit over an hour for A2, about 5 hours for the rest in B. The small trained part takes minutes |
| Disk | About 4 GB of features on M: |

It can run overnight, and can be stopped and resumed.

## Assumptions

- The photographer's name in the collection is right, and one person has one name. If someone uses two, a few photos aren't truly by strangers.
- Road photos still matter to Alex: the project is meant for photos people take, and this improves only those taken from the road.

## If it stops early

The result still says something useful: that the frozen encoder has nothing to add on roads. What would be left is training the encoder itself. That is far slower on this card (about 10 photos a second in a trial, for each pass), and needs its own plan.

# What was done

**Alex said go on 2026-12-29**, up to and including step C. Step D needs another go, for the download.

**Fixed before any result** (`src/astrolabe/road.py`, `scripts/train_road.py`, `conf/road.yaml`):

- **Photos near a held-out photo are left out.** With so many more training photos, some would be within 1 km of a `val` photo, and `val` would look better for that reason alone. 564,564 training photos by 10,790 people are left; `val` and `dev` are the same photos as before.
- **A1 is read two ways.** Training photos are small, but a user's photo and our test photos are larger. So the model taught with small photos is scored on `val` photos read from their large copies and from their small ones. The better of the two counts, because a new photo can be shrunk first.
- **A1 and A2 use one setting:** the everyday model's, with half of each batch road photos instead of a tenth. Both models in a comparison are trained afresh on the same everyday photos.
- **A2 has to beat both** the model with only the 40,388 road photos and the everyday model (-3.375) by 0.10.

**A1 passes, A2 misses (2026-12-30), so the work stops here until Alex decides.** Scores on the same 1,406 road `val` photos, by people no model here trained on. Higher (closer to zero) is better.

| Trained with | Road photos | Log score, large / small copy | Right country | Typical miss | Better on training photos by |
|---|---|---|---|---|---|
| Everyday model, in use today | 35,580 | -3.375 / not scored | 57% | 195 km | 9 points |
| Large copies | 35,157 | -3.445 / -3.382 | 59% / 58% | 176 / 171 km | 17 / 19 points |
| Small copies of the same photos | 35,157 | -3.449 / -3.430 | 57% / 58% | 184 / 195 km | 19 / 18 points |
| Small copies, 16 of 60 parts | 150,616 | **-3.321 / -3.323** | 60% / 60% | 144 / 157 km | 15 / 14 points |

- **A1, small copies: fine.** Read from large copies they cost 0.005 (range from 0.064 worse to 0.060 better); the mark allows 0.05.
- **A2, more photos: they help, but not by enough.** Against the same training with a quarter of the photos the gain is 0.129 (0.050 to 0.212) on large copies and 0.107 (0.033 to 0.184) on small ones. Against the everyday model it is only 0.054 (-0.029 to +0.138), and the mark is 0.10 against both.
- **Why both can be true:** with half of each batch road photos, the model learns its road photos by heart more than the everyday model does, where they were a tenth. So the setting fixed beforehand was probably not a good one. That was seen afterwards and hasn't been tested.

Two everyday training photos have no features; the everyday model was trained without them too. No tune, test or sealed photo was scored. The other 44 parts haven't been read.
