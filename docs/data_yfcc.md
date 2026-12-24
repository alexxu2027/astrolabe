# Everyday training photos from YFCC100M

## How to load them

```python
from astrolabe.yfcc import Shards
train = Shards("train")      # every finished shard; Shards("train", [0, 1]) reads only the first two
im, row = train[0]           # a PIL picture, faces already blurred, and its labels
train.rows                   # all labels as a table: lat, lon, country, cell, person, year, ...
```

`Shards` works as a PyTorch dataset with several workers. The photos are in `M:/astrolabe/yfcc/shards/NNN.tar`, plain tar files of JPEGs at most 500 pixels on the longest side. `NNN.parquet` next to each has one row per photo, with the photo's `offset` and `size` in the tar. It appears only when its tar is complete. Every shard is a random sample of the whole selection, so a model can start on the first ones.

Train on `train`, make choices on `val`, and leave `dev` alone until the end. `check/train_twins.parquet` lists the train photos that look the same as a `val` or `dev` photo; leave those out. It is written when all shards are done.

## What this is

YFCC100M is an open archive of 100 million photos and videos put on Flickr between 2004 and 2014. We read its whole list on 2026-12-24 and chose **253,284 photos by 37,820 photographers**, in 239 countries and territories and 5,497 hexagons (H3 resolution 3). They are cut into 26 shards of about 10,000. A small share is lost while fetching. `M:/astrolabe/yfcc/check.log` has the exact number saved and why the others were dropped.

| | Photos chosen | Photographers |
|---|---|---|
| train | 226,904 | 33,942 |
| val | 13,182 | 1,924 |
| dev | 13,198 | 1,954 |

## The rules, and what each one left

The rules come from `docs/plan_everyday.md`. The numbers we had to pick ourselves were set from these counts alone, before any model had seen a photo.

| Rule | Photos left |
|---|---|
| In the archive, videos included | 100,000,000 |
| A photo, licensed CC BY or CC BY-SA | 26,618,298 |
| It also has a position with Flickr accuracy 14 or better | 9,256,414 |
| The position isn't junk (0,0, whole degrees, latitude equal to longitude) | 9,255,911 |
| The photographer isn't in Im2GPS3k, in either half | 9,191,587 |
| Repeated shots dropped: within 10 minutes and 500 m of the photographer's last kept photo | 3,141,683 |
| At most 5 per photographer in one hexagon | 667,989 |
| On land, or within about 20 km of it | 666,088 |
| At most 50 per photographer | 512,478 |
| At most 13,500 per country and 1,500 per hexagon | 253,284 |

- **Licences.** 151,417 photos are CC BY 2.0 and 101,867 are CC BY-SA 2.0. The archive's list has no public domain photos. The photographer's name and the photo's page are kept for credit.
- **Countries.** Seven countries reach the cap, at 5.3% each: Canada, France, Germany, Italy, Spain, the United Kingdom and the United States. A cap of exactly 5% would have left fewer than 250,000 photos.
- **Spread.** Inside a country, each hexagon gives one photo, then each a second, and so on until the country is full. Quiet places are therefore used up before a big city gets more. Within a hexagon, everyone's first photo goes before anyone's second.
- **Splits.** A fixed hash of the photographer's Flickr id decides the split, so a photographer is never in two.

## What happens to each photo

1. It is downloaded into memory. The unblurred photo is never written to disk.
2. It is dropped if it is missing, broken, narrower than 150 pixels or blank.
3. It is compared with the 4,997 photos of Im2GPS3k and the OSV-5M sample, and dropped if it is a near-copy. The comparison uses two small summaries of how a photo looks. The tests show it finds copies that were resized and saved again at low quality. It is set to be cautious, so it also drops a few photos that only look alike: both matches in the first shard were of that kind.
4. Faces are found and blurred. The search is the one the road training photos had (640 pixels, also with the photo turned on its side) plus an upright one at 1,280 pixels, because these photos have many small faces.
5. It is saved again as a JPEG at quality 92, with no camera data, comments or colour profile.

The test photos themselves get a slower face search. On 800 archive photos ours found 97% of the faces over 12 pixels that the slower one finds, and fewer of the tiny ones (84% of those under 8 pixels). It took about a third of the time.

## Checks on the first shard

Shard 0 has 9,898 of its 10,000 photos. 90 were too narrow, 5 were missing, 5 were blank, none was broken and 2 were dropped as near-copies.

- No photographer is in two splits, and none is in Im2GPS3k.
- 3,000 saved photos were read back. None was broken and none carried any metadata.
- 32% of the photos have at least one blurred face.
- 60 random photos and 40 with faces were looked at by eye at thumbnail size, and 12 group shots at full size. All were real photos, and no clear face was left in them. Some statues, signs and mascots were blurred too.
- Landmarks we could recognise were where their coordinates say, such as Prague Castle, the Sydney skyline, the cathedrals of Frankfurt and Cologne, and the big Buddha in Hong Kong.

The same checks run on the whole set when the last shard is done, and go to `check.log`. The contact sheets still have to be looked at again then.

## Limits

- **Europe and rich countries are over-represented.** Twenty European countries make up 49% of the photos and all of Africa 2.3%. 126 countries and territories have fewer than 100 photos each.
- **The photos are old.** They end in 2014, and most are from 2008 to 2013. Phones, cars and shop signs have changed since. 1,598 photos have a date before 2000, and some of those are scans or wrong camera clocks. 81 have no usable date.
- **Positions come from the photographers.** Many were placed on a map by hand, so some are wrong. Country labels come from our own border file and can be off right at a border or on the coast.
- **Not every photo shows a place.** Food, pets, indoor shots and close-ups were left in, because people take those too.
- **Some faces are missed**, mostly tiny or half hidden ones.
- **Near-copies that were cropped, mirrored or heavily edited are not found.** The same place photographed by someone else is not a copy and stays in.
- **Other models know these photos.** GeoCLIP and PLONK's Flickr model learned from this archive, so their scores on `val` and `dev` mean nothing.

## Rebuilding it

`scripts/fetch_yfcc.py` has the steps `meta`, `scan`, `choose`, `tests`, `fetch` and `check`. Each can be stopped and started again. The same seed gives the same list. The rules are in `src/astrolabe/yfcc.py` and are tested in `tests/test_yfcc.py`. Lists with names, links or positions stay on `M:` and are never committed.
