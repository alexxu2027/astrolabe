"""Choosing the two sealed test sets: photos nobody looks at until a phase is finished.

The existing test halves have been scored many times while the tool was being
built, so choices could have drifted towards them. These sets are drawn once,
their lists are fingerprinted in eval/sealed.json, and `datasets.get` refuses
to hand them to a scoring script unless ASTROLABE_OPEN_SEALED=1 is set.
"""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from .geo import haversine_km

# Phones only: ordinary photos people take, not drones, scans or studio cameras.
PHONES = ("apple", "samsung", "google", "xiaomi", "huawei", "honor", "oppo", "vivo", "oneplus", "realme", "motorola",
          "nothing", "tecno", "infinix", "itel", "hmd global", "redmi", "poco", "fairphone")
TAKEN_FROM = "2024-06-01"  # after the training photos of every model we use
_OPEN = re.compile(r"^(cc0|public domain|cc by(-sa)? \d)", re.I)


def is_phone(make: str) -> bool:
    return str(make).strip().lower().startswith(PHONES)


def is_open(licence: str) -> bool:
    """CC0, public domain, CC BY or CC BY-SA. Not NC or ND."""
    return bool(_OPEN.match(str(licence).strip()))


def far_from(df: pd.DataFrame, others: pd.DataFrame, km: float) -> np.ndarray:
    """True for each photo at least `km` from every photo in `others`."""
    lat, lon = others["latitude"].to_numpy(float), others["longitude"].to_numpy(float)
    return np.array([float(np.min(haversine_km(a, o, lat, lon))) >= km
                     for a, o in zip(df["latitude"].astype(float), df["longitude"].astype(float))], dtype=bool)


def pick_road(df: pd.DataFrame, used: pd.DataFrame, cap: int, seed: int, km: float = 1.0) -> pd.DataFrame:
    """One photo per drive, no drive or spot shared with the `used` sample, at most `cap` per country."""
    df = df[~df["sequence"].isin(used["sequence"]) & ~df["id"].isin(used["id"])]
    df = df.sort_values("id").sample(frac=1.0, random_state=seed).drop_duplicates("sequence")
    df = df[far_from(df, used, km)]
    return df[df.groupby("country").cumcount() < cap].sort_values("id")


def pick_unseen(df: pd.DataFrame, used: pd.DataFrame, seen, cap: int, per_user: int, seed: int) -> pd.DataFrame:
    """As pick_road, but only photographers not in `seen`, with at most `per_user` photos each."""
    df = pick_road(df[~df["creator_username"].isin(seen)], used, cap=len(df), seed=seed)
    df = df.sample(frac=1.0, random_state=seed)
    df = df[df.groupby("creator_username").cumcount() < per_user]
    return df[df.groupby("country").cumcount() < cap].sort_values("id")


def fingerprint(path: Path) -> str:
    """SHA-256 of a list, ignoring Windows/Unix line endings (git may change them)."""
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def pick_everyday(df: pd.DataFrame, cap: int, seed: int, per_user_country: int = 2, per_user: int = 6,
                  km: float = 1.0) -> pd.DataFrame:
    """At most `cap` photos per country, spread over many photographers.

    One photographer gives at most 2 photos per country and 6 overall, and any
    two of theirs are at least `km` apart. Small countries choose first, so a
    traveller's few slots go where photos are scarce.
    """
    df = df.sort_values("id").sample(frac=1.0, random_state=seed)
    size = df.groupby("country")["id"].transform("size")
    df = df.assign(_n=size).sort_values(["_n", "country"], kind="stable").drop(columns="_n")
    kept: dict[str, list] = {}
    n: dict[str, int] = {}
    rows = []
    for r in df.itertuples():
        mine = kept.setdefault(r.user, [])
        if n.get(r.country, 0) >= cap or len(mine) >= per_user or sum(m[2] == r.country for m in mine) >= per_user_country:
            continue
        if any(float(haversine_km(r.latitude, r.longitude, a, b)) < km for a, b, _ in mine):
            continue
        mine.append((r.latitude, r.longitude, r.country))
        n[r.country] = n.get(r.country, 0) + 1
        rows.append(r.Index)
    return df.loc[rows].sort_values("id")
