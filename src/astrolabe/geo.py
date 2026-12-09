"""Distance and scoring helpers. All coordinates are in degrees."""

from __future__ import annotations

import numpy as np

EARTH_RADIUS_KM = 6371.0088  # mean Earth radius

# Standard geolocation thresholds (PIGEON / Im2GPS convention).
THRESHOLDS_KM = {
    "street": 1,
    "city": 25,
    "region": 200,
    "country": 750,
    "continent": 2500,
}

# GeoGuessr-style score used by the OSV-5M and PIGEON papers (not an official
# GeoGuessr formula): 5000 points for a perfect guess, decaying with distance.
GEOSCORE_SCALE_KM = 1492.7


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Great-circle distance in km. Inputs broadcast like numpy arrays."""
    lat1, lon1, lat2, lon2 = (np.radians(np.asarray(x, dtype=float)) for x in (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def geoscore(dist_km) -> np.ndarray:
    return 5000.0 * np.exp(-np.asarray(dist_km, dtype=float) / GEOSCORE_SCALE_KM)


def summarize(dist_km) -> dict:
    """Headline metrics for a set of guess distances (km)."""
    d = np.asarray(dist_km, dtype=float)
    if d.size == 0:
        raise ValueError("no distances to summarize")
    out = {"n": int(d.size)}
    for name, km in THRESHOLDS_KM.items():
        out[f"within_{km}km"] = float(np.mean(d <= km))
    out["median_km"] = float(np.median(d))
    out["mean_km"] = float(np.mean(d))
    out["geoscore"] = float(np.mean(geoscore(d)))
    return out
