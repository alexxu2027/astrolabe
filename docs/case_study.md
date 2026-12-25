# Case study: a photo locator that shows its reasons

**Draft, 2026-12-24.** The final numbers come from test sets that are still sealed.

Two ways to see it: the [step-by-step replay](../site/explainer/README.md) of one photo, and a [live demo](plan_demo.md) that takes your own photo. Both run on your own computer for now.

## The problem

Give a program a street photo and it can guess where it was taken. Most such programs return a pin, with no reason and no sign of when to distrust it. Astrolabe returns a map of where the photo could be, says how sure it is, and shows how much each piece of evidence pushed the answer.

It had to work on two kinds of photo: pictures from cars on ordinary roads, and the pictures people take.

## What it does

1. Five open models each give their view: four as a map on a grid of hexagons about 12,400 km² in size, one as a list of countries.
2. Two models I trained add their own evidence: one tells which side of the road people drive on, the other maps where everyday photos were taken. Each had to earn its place.
3. A weighted sum of the logs of these maps gives one map. Because it is a sum, each source's push is an exact number, not a story made up afterwards.
4. A switch judges how road-like the photo is and blends two sets of weights. A clearly everyday photo is also read whole, as three squares; any other photo is cut to its middle square.
5. A fitted curve turns the map's confidence into an honest percentage. Under 70% it says "not sure".

## Results so far

Scored on photographers that no setting was chosen on: 1,000 road photos and about 1,500 everyday ones.

| | Road: best single model | Road: combined | Everyday: best single model | Everyday: combined |
|---|---|---|---|---|
| Right country | 54.8% | **63.6%** | 65.1% | **71.7%** |
| Typical miss | 152 km | **108 km** | 172 km | **109 km** |
| Probability on the true hexagon, against an even spread | 407x | **1,369x** | 1,010x | **2,453x** |

"Best single model" is the one that puts the most probability on the true place: PLONK on roads, GeoCLIP on everyday photos.

When it says "confident", it is right 94% of the time on road photos (90 to 98%) and 99% on everyday ones (96 to 100%). It says so for 20% and 41% of photos.

## The models I trained

**Which side do people drive on?** The trap is a network that thinks "this looks like Japan, so left" and never looks at the traffic. Two things work against that:

- Half the training photos are mirrored and their label swapped, so a country's look says nothing about the answer. Leaving this out cost 2.7 points.
- Five models each skip a fifth of all countries. Every photo is judged by the model that never saw its country.

It is right 77% of the time over 197 countries it hadn't seen, where guessing gets 50%, and 99% of the time on the quarter it is surest about. In the combined map it raises the right country on road photos from 62.3% to 63.7% and changes nothing on everyday ones.

It is a ConvNeXt-tiny, trained with a hand-written PyTorch loop on one 8 GB graphics card.

**Where was this everyday photo taken?** I collected 250,502 openly licensed Flickr photos by 37,582 people, blurred the faces, added about 35,000 road photos, and trained a network on top of a frozen open image encoder (Meta's Perception Encoder). It spreads each answer over 3,608 areas, small where there are many photos and large where there are few. Alone, it names the right country for 61.5% of photos by people it never saw, and for 63.5% of the photos it trained on, so it isn't learning by heart. None of the photographers in the everyday test set is among its own.

In the combined map it now carries the most weight on everyday photos. Scored once on the test photos, it gave the true place about 47% more probability (range 19% to 92%), and the area that should hold the truth 90% of the time shrank from 260,000 to 211,000 km². The first guess hardly changed: the right country went from 70.8% to 71.7%, which could be chance, and the typical miss from 106 to 109 km. On road photos it helped only for photographers it had trained on, so it gets no weight in the road recipe.

## Keeping myself honest

**A bar before every look.** What counts as success is written and committed before each result is seen ([experiments](experiments.md), [clue rule](clue_rule.md)).

**The split was wrong, and I fixed it.** Settings were chosen on one half of the photos and scored on the other, but 68% of the scored road photos shared a photographer with the first half. Now each photographer is in one half only.

**Part of the road score is probably recognising the photographer.** PLONK's road model names the right country for 68% of photos by the most active photographers, and for 7% of the 45 by people it never saw. Two models without that link show nothing like that drop. The group is small, but the warning goes with every road score.

**Sealed test sets.** Three sets have never been scored: 3,889 road photos, 310 by photographers unknown to the training data, and 1,658 phone photos. They are opened once, at the end, and the result is published either way.

**Checking the explanation, not only the answer.** For the replay I hid one square of a photo at a time, in 180 places, and ran everything again. My first rule put brackets on patches of plain sky. The reason was that hiding *any* square in the middle cost 23 to 59 points of certainty, and no spot reliably cost more than another. So the replay marks nothing and says so.

The same test showed something useful. Hiding the sides changed almost nothing, because every image model cuts the photo to its middle square. I then [tested looking at the whole photo](plan_views.md), with the pass mark written first. It clearly helped on everyday photos, but on road photos the test could not rule out harm, so it did not pass. A [second version](plan_views_everyday.md) uses the whole photo only when a photo is clearly not a road photo. Scored once on the test photos, it passed: everyday photos gave the true place about 14% more probability than the middle square did (range 10% to 19%), and road photos barely changed, because only 15 of the 1,000 are affected. It is switched on, and raised the right country on everyday photos from 68.6% to 70.8%. Those photos take about three times as long.

## What didn't work

- **Utility poles.** Networks trained on cut-outs of poles do read them: they gave the true country about 73% more probability than the same networks trained on the space beside the pole. But the combined map gained nothing, probably because the whole-photo models already use what the poles show. I left the clue out.
- **Three times the training photos** added 0.1 points, which is nothing, at the same number of training steps.
- **Reading soil and distance to the sea** did no better than always giving the same answer.
- **A ready-made detector for bollards and signs.** Bollards are too rare in road photos, and signs were found in only 9% of them.
- **An open vision-language model** (Qwen3.5-9B, run on my own PC), asked in words where each photo was taken, added almost nothing to a map that already had my everyday-photo model: about 1% more probability on the true place, which could be chance. The bar was about 4%.
- **Ready-made readers for road-line colour** missed the bar twice. The second try got yellow right 12 times out of 16, just under the 80% required. I did not try a third setting. Before training my own reader, I checked whether it could pay off: with the colours in 400 photos read by eye, the map gained nothing. So I didn't build it.
- **Text on signs** is read, but it rarely helps on these photos.

## Privacy

Faces are blurred before any model sees a photo, and all results were redone that way. It cost at most 1.5 points of country accuracy. The face finder misses some: in a one-time check by eye of 144 everyday photos, 4 still had a recognisable face. No list of those photos was kept, so that check can't be repeated exactly.

The live demo stores nothing, removes a photo's hidden data in the browser, and never shows an area smaller than about 125 km across.

## Limits

- The same photo doesn't always get the same certainty, because two of the models draw at random. In 52 repeats on one photo the best country never changed, but its certainty was usually between 62% and 82%.
- Six in ten road answers come with "not sure", and those are right 47% of the time.
- The everyday model learned from photos taken up to 2014. How it does on newer phone photos will only be known when the sealed set is opened.
- The road photos all come from one source, Mapillary.
- Labels for the object trial and the road-line checks were made by an AI assistant, Claude, not by a person. Claude also wrote much of the code and ran the experiments, under my direction.
- StreetCLIP's licence doesn't allow commercial use.

## Tools

Python, PyTorch, timm, FastAPI, Hugging Face Transformers, DuckDB, Hydra, TensorBoard, scikit-learn, H3, OpenCV, pytest, Ruff and GitHub Actions.
