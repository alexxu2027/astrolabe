# Prior comparison

Sample: OSV-5M street photos (2,000, balanced by country). Higher is better except the median miss. Seconds per image are on the machine shown.

| Model | Right country | Within 1 km | 25 km | 200 km | 750 km | 2,500 km | Median miss | GeoScore | s / image |
|---|---|---|---|---|---|---|---|---|---|
| GeoCLIP | 24.5% | 0.1% | 3.3% | 18.2% | 41.8% | 69.1% | 1,056 km | 2,343 | 0.06 |
| PLONK (OSV-5M) | 56.3% | 0.0% | 10.8% | 54.1% | 71.6% | 84.3% | 158 km | 3,525 | 0.04 |
| StreetCLIP (zero-shot countries) | 35.9% | 0.2% | 6.2% | 25.8% | 53.1% | 78.3% | 664 km | 2,807 | 0.10 |
| OSV-5M baseline | 54.4% | 0.1% | 21.5% | 51.2% | 64.5% | 77.3% | 179 km | 3,257 | 0.05 |
