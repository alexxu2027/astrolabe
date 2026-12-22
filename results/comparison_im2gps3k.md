# Prior comparison

Sample: Im2GPS3k everyday Flickr photos (2,997). Higher is better except the median miss. Seconds per image are on the machine shown.

| Model | Right country | Within 1 km | 25 km | 200 km | 750 km | 2,500 km | Median miss | GeoScore | s / image |
|---|---|---|---|---|---|---|---|---|---|
| GeoCLIP | 64.4% | 13.2% | 32.0% | 47.1% | 65.7% | 82.2% | 258 km | 3,366 | 0.12 |
| PLONK (OSV-5M) | 54.4% | 0.2% | 14.4% | 37.9% | 57.2% | 76.7% | 468 km | 2,986 | 0.04 |
| PLONK (YFCC) | 65.2% | 6.1% | 35.8% | 51.4% | 65.9% | 79.9% | 168 km | 3,389 | 0.15 |
| StreetCLIP (zero-shot countries) | 51.9% | 0.0% | 2.6% | 13.6% | 41.2% | 76.7% | 1,199 km | 2,357 | 0.15 |
| OSV-5M baseline | 40.8% | 0.8% | 13.2% | 25.4% | 43.4% | 64.9% | 1,114 km | 2,388 | 0.05 |
