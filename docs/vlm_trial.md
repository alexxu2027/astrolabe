# Trial: an open vision-language model as a witness

Track C of `docs/plan_everyday.md`. The question: does an open model that can look at a photo and answer in words know something about where it was taken that our combined map doesn't?

## The model

We use Qwen3.5 from Alibaba, in three sizes. Each one's own page on Hugging Face says Apache 2.0, and the licence file in each download says the same. The exact versions are pinned in `src/astrolabe/vlm.py`. The weights are in the safetensors format, no code from the model's page is run, and everything stays on this PC.

The models run in 4 bits through bitsandbytes 0.51.0 (MIT). That was tested here with our PyTorch build before anything was planned around it. The shortcut that scores every country at once was compared with running each name in full on up to 13 names: the log scores agree to within about 0.2, which is rounding noise.

| Model | Memory at its peak | Seconds per photo, country question | Seconds per photo, 16 drawn places |
|---|---|---|---|
| Qwen3.5-2B | 2.5 to 3.5 GB | 0.7 to 0.8 | 2.4 |
| Qwen3.5-4B | 4.9 to 5.1 GB | 1.1 | 3.8 to 4.0 |
| Qwen3.5-9B | 6.3 GB | 1.3 to 1.5 | about 5 |

## How it is asked

1. **Country.** The model is asked for the country's name only. We then read off how likely it finds each of 247 names, so every country gets a probability. Other common names, such as England or Czechia, are added to their country.
2. **Place.** The model writes 16 short answers of the form "town, country (latitude, longitude)". Where the answers agree, the map is sharp; where they scatter, it is wide.

The two are mixed into one map with a small background everywhere. What a photo's text or an answer says is only ever matched against country names and numbers.

## The photos used for choosing

No test photo is among them. `a` is for choosing and `b` for confirming, and they share no photographer.

- **Road:** 400 + 400 from our road training photos, one per photographer, at most 4 per country in each half.
- **Everyday:** 400 + 400 from the `val` split of the Flickr photos, at most 4 per photographer (267 and 265 photographers).


## Practice results, and the settings fixed for try 1 (2026-12-24)

Everyday practice photos, fitted on `a` and checked on `b` (400 each, no photographer in both). The score is the average log probability of the true hexagon, so nearer to zero is better.

| Qwen3.5-9B | `a` | `b` |
|---|---|---|
| Country question, right country at the first guess | 42.5% | 42.5% |
| Country question alone, score | -6.782 | -6.598 |
| With the 16 drawn places added, score | -6.532 | -6.114 |

- The drawn places help on both halves. The short form of the place question was asked of all 800 photos, the longer one of only 132, so the short one is used.
- The longer country question ("clues") was no better on `a` (score -6.830), so it was not asked on `b`.
- The settings are in `results/vlm_settings_C1.json`, written before any tune photo was asked about. Backgrounds from 0.001 to 0.01 scored the same to within 0.003; 0.01 was taken as the safest when the model is badly wrong.
- Road practice photos were not used to fit these: the source is meant for everyday photos.
- 42.5% is not comparable with the combined map's 68.6%, which is measured on other photos.

**A difference to keep in mind:** the everyday practice photos are at most 500 px on the long side, the everyday tune photos are usually about 1,024 px (shrunk to 768 x 768 pixels in all before asking). The model sees more detail in the tune photos than in the ones its settings were fitted on, so the settings may be a little too cautious there. Noted before any score.

## Try 1, scored once on 2026-12-25: it does not pass

Every tune photo was asked both questions (1,499 everyday, 1,000 road), with the settings above. Added to today's map, which already has our own everyday model:

| Photos | Gain (95% range) | Bar |
|---|---|---|
| Everyday | +0.014 (-0.006 to +0.028) | at least 0.04, range above zero |
| Road | -0.005 (-0.011 to +0.001) | low end no worse than -0.01 |

So it gives the true place about 1% more probability on everyday photos, which could be chance, and it just misses the bar on road photos too. It is not used, and this version is not scored again. The plan allows two more versions; whether to try one is Alex's call.

**What this doesn't say:** it was not compared with the map from before our own model, so we don't know whether it would have helped there. It tests this one model, at this size, asked in this way.
