"""Everyday training photos from YFCC100M, Flickr's open archive (2004 to 2014).

The rules that decide which photos are used, which split a photographer is in,
and how a saved photo is cleaned. Nothing here downloads anything; that is
scripts/fetch_yfcc.py. docs/data_yfcc.md says in plain words what came out.

To read the finished photos:

    from astrolabe.yfcc import Shards
    train = Shards("train")          # every finished shard; Shards("train", [0, 1]) for the first two
    im, row = train[0]               # a PIL picture with faces already blurred, and its row of labels
    train.rows                       # the labels of all of them (lat, lon, country, cell, person, ...)
"""

from __future__ import annotations

import hashlib
import io
import re
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from .trainset import BIG

HOME = BIG / "yfcc"
BUCKET = "https://multimedia-commons.s3-us-west-2.amazonaws.com"

MIN_ACCURACY = 14  # Flickr's scale: 11 is a city, 16 a street
BURST_MINUTES = 10
BURST_KM = 0.5
PER_PERSON_CELL = 5
PER_PERSON = 50


# --- one photo ---------------------------------------------------------------

def photo_key(download_url: str) -> str:
    """The name of a photo in the archive: the MD5 of its Flickr address, each byte written without its leading zero.

    The odd spelling is the archive's own (documented by the public yfcc100m
    package) and was checked against the archive before use.
    """
    return "".join(f"{b:x}" for b in hashlib.md5(download_url.encode()).digest())


def photo_url(key: str) -> str:
    return f"{BUCKET}/data/images/{key[:3]}/{key[3:6]}/{key}.jpg"


def split_of(uid: str) -> str:
    """Which split a photographer is in, for good: 90% train, 5% val, 5% dev."""
    n = zlib.crc32(uid.encode()) % 100
    return "train" if n < 90 else "val" if n < 95 else "dev"


def person(uid: str) -> str:
    """A short stand-in for the photographer, so that code can group by person without the Flickr id."""
    return hashlib.sha256(uid.encode()).hexdigest()[:16]


_CC = re.compile(r"creativecommons\.org/licenses/(by|by-sa)/(\d\.\d)")


def licence_of(name: str, url: str) -> str | None:
    """A short licence name if we may use the photo, else None. Anything non-commercial or no-derivatives is None."""
    m = _CC.search(url or "")
    if m:
        return f"CC {m[1].upper()} {m[2]}"
    u, n = (url or "").lower(), (name or "").lower()
    if "publicdomain/zero" in u:
        return "CC0"
    if "publicdomain/mark" in u:
        return "Public domain mark"
    if "flickr.com/commons/usage" in u or "no known copyright" in n:
        return "No known copyright restrictions"
    if "usa.gov/copyright" in u or "united states government" in n:
        return "US government work"
    return None


def real_spot(lat, lon) -> np.ndarray:
    """False for positions that can't be a real reading: off the globe, 0,0, whole degrees, or latitude equal to longitude."""
    lat, lon = np.asarray(lat, float), np.asarray(lon, float)
    ok = np.isfinite(lat) & np.isfinite(lon) & (np.abs(lat) <= 90) & (np.abs(lon) <= 180)
    ok &= ~((np.abs(lat) < 0.1) & (np.abs(lon) < 0.1))
    ok &= ~((lat == np.round(lat)) & (lon == np.round(lon)))
    return ok & (lat != lon)


# --- choosing ----------------------------------------------------------------

def drop_bursts(df: pd.DataFrame, minutes: float = BURST_MINUTES, km: float = BURST_KM) -> pd.DataFrame:
    """Drop repeated shots: a photo within `minutes` and `km` of the photographer's last kept one.

    Needs uid, id, lat, lon and taken (seconds). A photo without a time counts as taken together with their other undated ones.
    """
    df = df.sort_values(["uid", "taken", "id"], kind="stable")
    new = (df["uid"] != df["uid"].shift()).to_numpy()
    t = df["taken"].fillna(-1e12).to_numpy(float)
    lat, lon = np.radians(df["lat"].to_numpy(float)), np.radians(df["lon"].to_numpy(float))
    # Near enough at these distances: a flat map with longitude shrunk by latitude.
    x, y = (6371.0 * lon * np.cos(lat)).tolist(), (6371.0 * lat).tolist()
    t, new, gap, far = t.tolist(), new.tolist(), minutes * 60, km * km
    keep = np.zeros(len(df), bool)
    t0 = x0 = y0 = 0.0
    for i in range(len(t)):
        if new[i] or t[i] - t0 > gap or (x[i] - x0) ** 2 + (y[i] - y0) ** 2 > far:
            keep[i] = True
            t0, x0, y0 = t[i], x[i], y[i]
    return df[keep]


def cap_people(df: pd.DataFrame, seed: int, per_cell: int = PER_PERSON_CELL, per_person: int = PER_PERSON) -> pd.DataFrame:
    """At most `per_cell` photos per photographer in one hexagon and `per_person` in all.

    Someone over the total keeps photos from as many hexagons as possible,
    beginning with the hexagons where the fewest people took photos.
    """
    df = df.sort_values("id").sample(frac=1.0, random_state=seed)
    df = df.assign(nth=df.groupby(["uid", "cell"], observed=True).cumcount())
    df = df[df["nth"] < per_cell]
    busy = df.drop_duplicates(["uid", "cell"])["cell"].value_counts()
    df = df.assign(_busy=df["cell"].map(busy).astype(int)).sort_values(["nth", "_busy"], kind="stable")
    return df[df.groupby("uid", observed=True).cumcount() < per_person].drop(columns="_busy")


def spread(df: pd.DataFrame, per_country: int, per_cell: int, seed: int) -> pd.DataFrame:
    """At most `per_country` photos per country, dealt out evenly over its hexagons, and `per_cell` per hexagon.

    Each hexagon in a country gives one photo, then each a second, and so on
    until the country is full, so quiet places are used up before a big city
    gets more. Inside a hexagon every photographer's first photo goes before anyone's second.
    """
    df = df.sort_values("id").sample(frac=1.0, random_state=seed).sort_values("nth", kind="stable")
    turn = df.groupby("cell", observed=True).cumcount()
    df = df.assign(_turn=turn)[turn < per_cell]
    df = df.sample(frac=1.0, random_state=seed + 1).sort_values("_turn", kind="stable")
    return df[df.groupby("country", observed=True).cumcount() < per_country].drop(columns="_turn")


# --- near-copies of test photos ----------------------------------------------

def _gray(im: Image.Image, w: int, h: int) -> np.ndarray:
    return np.asarray(im.convert("L").resize((w, h), Image.BOX), float)


def _pack(bits: np.ndarray) -> np.uint64:
    return np.packbits(bits.ravel()).view(">u8")[0].astype(np.uint64)


def look(im: Image.Image) -> tuple[np.uint64, np.uint64]:
    """Two 64-bit summaries of how a photo looks, hardly changed by resizing or recompressing.

    The first says which slow light-dark waves are stronger than usual (pHash),
    the second whether each patch is darker than the patch to its right (dHash).
    """
    from scipy.fft import dctn

    low = dctn(_gray(im, 32, 32), norm="ortho")[:8, :8].ravel()
    small = _gray(im, 9, 8)
    return _pack(low > np.median(low[1:])), _pack(small[:, :-1] < small[:, 1:])


MAX_BITS = (10, 12)  # two photos are copies when both summaries differ by at most this many of their 64 bits


def copies(looks: np.ndarray, tests: np.ndarray, max_bits: tuple[int, int] = MAX_BITS) -> np.ndarray:
    """True for each row of `looks` (n, 2) that is a near-copy of any row of `tests` (m, 2)."""
    looks, tests = np.asarray(looks, np.uint64).reshape(-1, 2), np.asarray(tests, np.uint64).reshape(-1, 2)
    out = np.zeros(len(looks), bool)
    for a in range(0, len(looks), 2000):
        part = looks[a:a + 2000, None, :]
        bits = np.bitwise_count(part ^ tests[None])
        out[a:a + 2000] = ((bits[..., 0] <= max_bits[0]) & (bits[..., 1] <= max_bits[1])).any(axis=1)
    return out


# --- saving and reading ------------------------------------------------------

def clean_jpeg(im: Image.Image, long_side: int = 500, quality: int = 92) -> tuple[bytes, int, int]:
    """The photo as JPEG bytes with nothing but the picture in them: no EXIF, comments or colour profile."""
    im = im.convert("RGB")
    s = long_side / max(im.size)
    if s < 1:
        im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
    im = Image.fromarray(np.asarray(im))  # pixels only: a JPEG comment would otherwise be carried over
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=quality)
    return buf.getvalue(), im.width, im.height


class Shards:
    """The finished photos of one split ("train", "val", "dev", or None for all), read straight out of the tar files.

    Works as a PyTorch dataset with several workers: files are opened on first use in each process.
    """

    def __init__(self, split: str | None = "train", shards: list[int] | None = None, home: Path = HOME):
        self.home = Path(home) / "shards"
        files = sorted(self.home.glob("*.parquet"))
        if shards is not None:
            files = [f for f in files if int(f.stem) in set(shards)]
        if not files:
            raise FileNotFoundError(f"no finished shards in {self.home}")
        rows = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        self.rows = rows if split is None else rows[rows["split"] == split].reset_index(drop=True)
        self._where = list(zip(self.rows["shard"].tolist(), self.rows["offset"].tolist(), self.rows["size"].tolist()))
        self._open: dict[int, object] = {}

    def __len__(self) -> int:
        return len(self._where)

    def bytes(self, i: int) -> bytes:
        shard, offset, size = self._where[i]
        f = self._open.get(shard)
        if f is None:
            f = self._open[shard] = open(self.home / f"{shard:03d}.tar", "rb")
        f.seek(offset)
        return f.read(size)

    def __getitem__(self, i: int):
        return Image.open(io.BytesIO(self.bytes(i))).convert("RGB"), self.rows.iloc[i]

    def __getstate__(self):  # open files can't be handed to another process
        return {**self.__dict__, "_open": {}}
