# Prior comparison

Sample: Im2GPS3k everyday Flickr photos (2,997). Higher is better except the median miss. Seconds per image are on the machine shown.

| Model | Right country | Within 1 km | 25 km | 200 km | 750 km | 2,500 km | Median miss | GeoScore | s / image |
|---|---|---|---|---|---|---|---|---|---|
| GeoCLIP | 65.2% | 13.2% | 32.2% | 48.1% | 66.6% | 82.3% | 241 km | 3,406 | 0.04 |
| PLONK (OSV-5M) | 56.4% | 0.2% | 14.3% | 38.5% | 57.9% | 77.8% | 450 km | 3,022 | 0.13 |
| PLONK (YFCC) | 66.5% | 5.8% | 36.5% | 52.5% | 67.5% | 81.9% | 153 km | 3,471 | 0.13 |
| StreetCLIP (zero-shot countries) | 52.0% | 0.0% | 2.6% | 13.6% | 41.8% | 77.5% | 1,149 km | 2,388 | 0.00 |
| OSV-5M baseline | 41.9% | 0.7% | 13.4% | 25.5% | 43.2% | 65.4% | 1,104 km | 2,394 | 0.04 |
