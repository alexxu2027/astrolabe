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

