"""Download the map data for looking up names: Overture Places (13 GB) and the full GeoNames list (0.6 GB).

Everything goes to M:/astrolabe/names. A stopped download goes on where it was; every Overture file is checked
against the store's own checksum, every GeoNames zip against its own.

Usage: python scripts/fetch_names.py
"""

import hashlib
import re
import subprocess
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from astrolabe.trainset import BIG

NAMES = BIG / "names"
RELEASE = "2026-12-16.0"
STORE = "https://overturemaps-us-west-2.s3.amazonaws.com/"
GEONAMES = "https://download.geonames.org/export/dump/"
PART = 64 * 2**20  # the store's upload piece; its checksum is made from the pieces


def listing() -> list[tuple[str, int, str]]:
    url = f"{STORE}?list-type=2&prefix=release/{RELEASE}/theme=places/type=place/"
    xml = urllib.request.urlopen(url, timeout=60).read().decode()
    if "<IsTruncated>false" not in xml:
        raise RuntimeError("the list of files is not complete")
    return [(k, int(s), e) for k, e, s in
            re.findall(r"<Key>([^<]+\.parquet)</Key>.*?<ETag>&quot;([^&]+)&quot;</ETag>.*?<Size>(\d+)</Size>", xml)]


def store_checksum(f: Path) -> str:
    parts = []
    with f.open("rb") as h:
        while piece := h.read(PART):
            parts.append(hashlib.md5(piece).digest())
    return f"{hashlib.md5(b''.join(parts)).hexdigest()}-{len(parts)}"


def get(url: str, f: Path) -> None:
    f.parent.mkdir(parents=True, exist_ok=True)
    half = f.with_name(f.name + ".part")
    subprocess.run(["curl", "-sSf", "--retry", "8", "--retry-all-errors", "-C", "-", "-o", str(half), url], check=True)
    half.replace(f)


def place_file(row: tuple[str, int, str]) -> str:
    key, size, etag = row
    f = NAMES / "overture" / RELEASE / key.rsplit("/", 1)[1]
    if not f.exists():
        get(STORE + key, f)
    if f.stat().st_size != size or store_checksum(f) != etag:
        raise RuntimeError(f"{f.name} does not match the store's checksum")
    return f"{f.name[:10]} ok, {size / 1e9:.2f} GB"


def town_file(name: str) -> str:
    f = NAMES / "geonames" / name
    if not f.exists():
        get(GEONAMES + name, f)
    with zipfile.ZipFile(f) as z:
        if z.testzip():
            raise RuntimeError(f"{name} is damaged")
    return f"{name} ok, {f.stat().st_size / 1e9:.2f} GB"


def main() -> int:
    files = listing()
    print(f"{len(files)} files, {sum(s for _, s, _ in files) / 1e9:.2f} GB", flush=True)
    with ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(town_file, n) for n in ("allCountries.zip", "alternateNamesV2.zip")]
        jobs += [pool.submit(place_file, r) for r in files]
        for j in jobs:
            print(j.result(), flush=True)
    print("all here", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
