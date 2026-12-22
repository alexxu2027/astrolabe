"""Country lookup for guesses, and country names and centres for text prompts.

A guess gets the country of the nearest labelled OSV-5M test image. The
evaluation sample is excluded from that reference set. This uses the same
labels as the ground truth, territories included (Réunion is RE, not France),
so "right country" means the same thing on both sides. Near borders it can
be wrong by a few km, which is fine for scoring.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

# pycountry's official names don't make natural prompts. Override the awkward ones.
_NAME_OVERRIDES = {
    "BO": "Bolivia", "BQ": "Caribbean Netherlands", "CD": "Democratic Republic of the Congo",
    "CG": "Republic of the Congo", "CI": "Ivory Coast", "CZ": "Czech Republic", "FM": "Micronesia",
    "GB": "United Kingdom", "IR": "Iran", "KP": "North Korea", "KR": "South Korea", "LA": "Laos",
    "MD": "Moldova", "MF": "Saint Martin", "PS": "Palestine", "RU": "Russia", "SX": "Sint Maarten",
    "SY": "Syria", "TW": "Taiwan", "TZ": "Tanzania", "VE": "Venezuela", "VN": "Vietnam",
    "VG": "British Virgin Islands", "VI": "U.S. Virgin Islands", "XK": "Kosovo", "TR": "Turkey",
}


def country_name(iso2: str) -> str:
    if iso2 in _NAME_OVERRIDES:
        return _NAME_OVERRIDES[iso2]
    import pycountry

    c = pycountry.countries.get(alpha_2=iso2)
    if c is None:
        return iso2
    return getattr(c, "common_name", None) or c.name


def _unit_xyz(lat, lon) -> np.ndarray:
    lat, lon = np.radians(np.asarray(lat, float)), np.radians(np.asarray(lon, float))
    return np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)


class CountryLookup:
    def __init__(self, labels_csv: Path, exclude_ids: Iterable[str] = ()):
        df = pd.read_csv(labels_csv, usecols=["id", "latitude", "longitude", "country"], dtype={"id": str})
        df = df.dropna(subset=["latitude", "longitude", "country"])
        df = df[~df["id"].isin(set(exclude_ids))]
        self.codes = df["country"].to_numpy()
        self._tree = cKDTree(_unit_xyz(df["latitude"], df["longitude"]))
        self._df = df

    def country_of(self, lats, lons) -> np.ndarray:
        _, idx = self._tree.query(_unit_xyz(lats, lons))
        return self.codes[idx]

    def centres(self) -> pd.DataFrame:
        """One representative point per country: the mean direction of its images."""
        xyz = _unit_xyz(self._df["latitude"], self._df["longitude"])
        g = pd.DataFrame(xyz, columns=["x", "y", "z"]).groupby(self._df["country"].to_numpy()).mean()
        lat = np.degrees(np.arctan2(g["z"], np.hypot(g["x"], g["y"])))
        lon = np.degrees(np.arctan2(g["y"], g["x"]))
        out = pd.DataFrame({"country": g.index, "lat": lat.to_numpy(), "lon": lon.to_numpy()})
        out["name"] = [country_name(c) for c in out["country"]]
        return out.reset_index(drop=True)
