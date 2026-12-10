# Prior comparison

Sample: `eval/osv5m_sample_2000.csv` (2,000 street-level images, balanced across countries). Higher is better except the median miss. Seconds per image are on the machine shown.

| Model | Right country | Within 1 km | 25 km | 200 km | 750 km | 2,500 km | Median miss | GeoScore | s / image |
|---|---|---|---|---|---|---|---|---|---|
| GeoCLIP | 24.3% | 0.1% | 3.3% | 18.1% | 41.9% | 69.0% | 1,056 km | 2,345 | 1.71 |
| PLONK (OSV-5M) | 56.4% | 0.0% | 10.8% | 54.4% | 71.7% | 84.3% | 155 km | 3,529 | 0.04 |
| StreetCLIP (zero-shot countries) | 36.0% | 0.2% | 6.2% | 25.8% | 53.2% | 78.3% | 663 km | 2,810 | 0.10 |
| OSV-5M baseline | 54.5% | 0.1% | 21.6% | 51.4% | 64.5% | 77.3% | 174 km | 3,259 | 0.04 |
