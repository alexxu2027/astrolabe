# Prior comparison

Sample: `eval/osv5m_sample_2000.csv` (2,000 street-level images, balanced across countries). Higher is better except the median miss. Seconds per image are on the machine shown.

| Model | Right country | Within 1 km | 25 km | 200 km | 750 km | 2,500 km | Median miss | GeoScore | s / image |
|---|---|---|---|---|---|---|---|---|---|
| GeoCLIP | 24.3% | 0.1% | 3.3% | 18.1% | 41.9% | 69.0% | 1,056 km | 2,345 | 1.71 |
