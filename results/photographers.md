# Road scores by photographer

Share of road test photos put in the right country, grouped by how many OSV-5M **training** photos the same person took. PLONK (road) and the OSV-5M baseline learned from those training photos. We don't know of any such link for StreetCLIP and GeoCLIP. In brackets: the 95% range, redrawing whole countries and whole photographers.

| Model | none (45 photos) | 1 to 999 (946 photos) | 1,000 or more (1,009 photos) |
|---|---|---|---|
| PLONK (road-trained) | 7% (0% to 16%) | 47% (41% to 52%) | 68% (62% to 75%) |
| OSV-5M baseline | 9% (2% to 19%) | 43% (37% to 48%) | 68% (63% to 72%) |
| StreetCLIP | 27% (12% to 44%) | 35% (30% to 40%) | 37% (32% to 42%) |
| GeoCLIP | 29% (15% to 43%) | 22% (18% to 26%) | 26% (21% to 32%) |

97.8% of the photos are by someone in the training list. The group without is small and may be harder places too, so the size of the drop is uncertain; that it only hits the two models trained on OSV-5M points to the photographers.

For a road test with only unseen photographers, the shard we have holds 480 more photos by 215 people in 64 countries, at most five per person and not in any set of ours.
