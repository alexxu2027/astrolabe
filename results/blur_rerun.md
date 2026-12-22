# Before and after blurring faces

Before: the results on `main`, from photos as they are. After: the same photos with faces blurred. PLONK draws at random, so its scores move a little between runs by themselves.

| Test set | Model | Right country | | Within 200 km | | Median miss | |
|---|---|---|---|---|---|---|---|
| | | before | after | before | after | before | after |
| osv5m | geoclip | 24.3% | 24.5% | 18.1% | 18.2% | 1,056 km | 1,056 km |
| osv5m | streetclip | 36.0% | 35.9% | 25.8% | 25.8% | 663 km | 664 km |
| osv5m | plonk | 56.4% | 56.3% | 54.4% | 54.1% | 155 km | 158 km |
| osv5m | osv5m_baseline | 54.5% | 54.4% | 51.4% | 51.2% | 174 km | 179 km |
| im2gps3k | geoclip | 65.6% | 64.4% | 48.1% | 47.1% | 241 km | 258 km |
| im2gps3k | streetclip | 52.8% | 51.9% | 13.6% | 13.6% | 1,149 km | 1,199 km |
| im2gps3k | plonk | 55.3% | 54.4% | 38.5% | 37.9% | 450 km | 468 km |
| im2gps3k | plonk_yfcc | 66.7% | 65.2% | 52.5% | 51.4% | 153 km | 168 km |
| im2gps3k | osv5m_baseline | 41.3% | 40.8% | 25.5% | 25.4% | 1,104 km | 1,114 km |
