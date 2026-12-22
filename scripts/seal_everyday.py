"""Build the sealed everyday-photo test set from Wikimedia Commons.

Phone photos taken since June 2024 (after every model we use was trained), with
the phone's own GPS position and a licence that allows reuse. Found by searching
around towns picked at random in every country.

Three steps, each safe to stop and restart:
  search    candidates per country -> data/sealed_everyday/pool/<country>.json
  pick      the final list -> data/sealed_everyday/sealed_everyday.csv, fingerprint in eval/sealed.json
  download  1280 px copies, saved without their metadata -> data/sealed_everyday/images/

The list and photos stay local (data/ is gitignored). Searches run one at a
time, under 10 a minute; downloads one every 3 seconds.

Usage: uv run python scripts/seal_everyday.py {search,pick,download} [--countries KE FR]
"""

import argparse
import io
import json
import re
import threading
import time

import numpy as np
import pandas as pd
import requests
from PIL import Image, ImageOps

from astrolabe.datasets import ROOT, SEALED
from astrolabe.geo import haversine_km
from astrolabe.sealed import TAKEN_FROM, fingerprint, is_open, is_phone, pick_everyday

DS = SEALED["sealed_everyday"]
OUT = DS.sample.parent
POOL = OUT / "pool"
API = "https://commons.wikimedia.org/w/api.php"
SEED, CAP, TOWNS, ENOUGH = 2026, 15, 6, 12  # stop a country's search at 12 photographers (2 photos each, 15 needed)
PHOTO_GAP = 3.0  # seconds between downloads; two at a time without a pause got us blocked for a while
GAP = 7.0  # seconds between API requests: Wikimedia allows 10 a minute without contact details
last = [0.0]
local = threading.local()


def fetch(url: str, **params) -> requests.Response:
    """GET that waits when the server asks it to."""
    if not hasattr(local, "s"):
        local.s = requests.Session()
        local.s.headers["User-Agent"] = "photo-geolocation-research/0.1 (non-commercial test set) python-requests"
    for attempt in range(6):
        try:
            r = local.s.get(url, params=params or None, timeout=60)
            if r.status_code == 200:
                return r
            if r.status_code not in (429, 500, 502, 503, 504):
                r.raise_for_status()
            wait = r.headers.get("Retry-After", "")
            wait = int(wait) + 1 if wait.isdigit() else 15 * 2**attempt
        except (requests.ConnectionError, requests.Timeout):
            wait = 5 * 2**attempt
        time.sleep(wait)  # all of it: the server means what it says (often 10 minutes)
    raise RuntimeError(f"gave up on {url}")


def ask(**params) -> dict:
    """One API question, asked again after a wait while the search is busy."""
    for attempt in range(6):
        time.sleep(max(0.0, last[0] + GAP - time.time()))
        last[0] = time.time()
        d = fetch(API, **params).json()
        code = d.get("error", {}).get("code", "")
        if not code:
            return d
        if "busy" not in code and code not in ("ratelimited", "maxlag"):
            raise RuntimeError(d["error"])
        time.sleep(min(5 * 2**attempt, 120))
    raise RuntimeError("the search stayed busy")


def around(lat: float, lon: float, offset: int) -> list[dict]:
    d = ask(action="query", format="json", generator="search", gsrnamespace=6, gsrlimit=50, gsroffset=offset,
              gsrsort="create_timestamp_desc", colimit="max", coprop="type|globe", prop="coordinates|imageinfo",
              gsrsearch=f'filemime:image/jpeg nearcoord:40km,{lat},{lon} -incategory:"Media from iNaturalist"',
              iiprop="url|user|size|extmetadata|commonmetadata", iiurlwidth=1280,
              iiextmetadatafilter="LicenseShortName|Artist")
    rows = []
    for p in d.get("query", {}).get("pages", {}).values():
        info = (p.get("imageinfo") or [{}])[0]
        exif = {m["name"]: m["value"] for m in (info.get("commonmetadata") or [])}
        ext = info.get("extmetadata") or {}
        spot = [c for c in p.get("coordinates", []) if c.get("type") == "camera" and c.get("globe") == "earth"]
        taken = str(exif.get("DateTimeOriginal", ""))[:10].replace(":", "-")
        licence = ext.get("LicenseShortName", {}).get("value", "")
        if not (spot and "GPSLatitude" in exif and is_phone(exif.get("Make", "")) and is_open(licence)
                and re.fullmatch(r"\d{4}-\d\d-\d\d", taken) and taken >= TAKEN_FROM and info.get("thumburl")):
            continue
        rows.append({"id": str(p["pageid"]), "latitude": spot[0]["lat"], "longitude": spot[0]["lon"], "taken": taken,
                     "phone": exif["Make"], "user": info["user"], "licence": licence, "title": p["title"],
                     "artist": re.sub(r"<[^>]+>", "", ext.get("Artist", {}).get("value", "")).strip(),
                     "url": info["thumburl"].split("?")[0]})
    return rows


def search_country(job) -> str:
    code, towns = job
    f = POOL / f"{code}_.json"  # the underscore because CON and similar names are reserved on Windows
    if f.exists():
        return code
    found: dict[str, dict] = {}
    for lat, lon in towns:
        for offset in (0, 50):
            rows = around(lat, lon, offset)
            found.update({r["id"]: r for r in rows})
            if len({r["user"] for r in rows}) > 3:
                break  # varied enough; a second page is for places one person photographed a lot
        if len({r["user"] for r in found.values()}) >= ENOUGH:
            break
    f.write_text(json.dumps(list(found.values()), ensure_ascii=False), encoding="utf-8")
    return code


def search(only: list[str] | None) -> None:
    POOL.mkdir(parents=True, exist_ok=True)
    cities = pd.read_csv(ROOT / "data" / "geonames" / "cities15000.txt", sep="\t", header=None, usecols=[4, 5, 8],
                         names=["lat", "lon", "country"], quoting=3, keep_default_na=False)
    rng = np.random.default_rng(SEED)
    jobs = []
    for code, g in cities.groupby("country"):
        g = g.sample(frac=1.0, random_state=int(rng.integers(2**31)))
        towns = []
        for a, o in zip(g["lat"], g["lon"]):  # towns at least 80 km apart, so the searches don't overlap
            if all(float(haversine_km(a, o, b, p)) >= 80 for b, p in towns):
                towns.append((a, o))
            if len(towns) == TOWNS:
                break
        if not only or code in only:
            jobs.append((code, towns))
    t, bad = time.time(), []
    for i, job in enumerate(jobs, 1):  # one at a time: Commons says so when its search is busy
        try:
            search_country(job)
        except Exception as e:
            bad.append(f"{job[0]}: {e}")
        if i % 5 == 0 or i == len(jobs):
            print(f"{i}/{len(jobs)} countries, {time.time() - t:.0f} s, {len(bad)} failed", flush=True)
    if bad:
        raise SystemExit("Run search again for these:\n" + "\n".join(bad))


def load_pool() -> pd.DataFrame:
    from astrolabe.borders import Borders
    df = pd.DataFrame([r for f in sorted(POOL.glob("*.json")) for r in json.loads(f.read_text(encoding="utf-8"))])
    df = df.drop_duplicates("id").reset_index(drop=True)
    df["country"] = Borders().country_of(df["latitude"], df["longitude"], max_sea_km=20)
    return df[df["country"] != ""]


def pick() -> None:
    if DS.sample.exists():
        raise SystemExit(f"{DS.sample} already exists; a sealed set is drawn once.")
    df = load_pool()
    out = pick_everyday(df, CAP, SEED)
    out["path"] = out["id"] + ".jpg"
    out.to_csv(DS.sample, index=False, lineterminator="\n", encoding="utf-8")
    n = out["country"].value_counts()
    f = ROOT / "eval" / "sealed.json"
    log = json.loads(f.read_text()) if f.exists() else {}
    log[DS.name] = {"photos": len(out), "countries": len(n), "max_per_country": int(n.max()), "seed": SEED,
                    "photographers": int(out["user"].nunique()), "taken_from": out["taken"].min(),
                    "taken_to": out["taken"].max(), "sha256": fingerprint(DS.sample), "opened": []}
    f.write_text(json.dumps(log, indent=2) + "\n")
    print(f"pool {len(df)}; picked {len(out)} photos, {len(n)} countries, {out['user'].nunique()} photographers")


def save(job) -> str | None:
    id, url = job
    f = DS.images / f"{id}.jpg"
    if f.exists():
        return None
    try:
        with Image.open(io.BytesIO(fetch(url).content)) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
        clean = Image.new("RGB", im.size)  # pixels only: no GPS or other metadata
        clean.paste(im)
        tmp = f.with_suffix(".part")
        clean.save(tmp, "JPEG", quality=92)
        tmp.replace(f)
    except Exception as e:  # reported at the end, never skipped silently
        return f"{id}: {e}"
    return None


def download() -> None:
    DS.images.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DS.sample, dtype={"id": str}, keep_default_na=False)
    t, bad = time.time(), []
    todo = [(i, u) for i, u in zip(df["id"], df["url"]) if not (DS.images / f"{i}.jpg").exists()]
    print(f"{len(todo)} of {len(df)} photos to download", flush=True)
    for i, job in enumerate(todo, 1):
        if err := save(job):
            bad.append(err)
        if i % 50 == 0 or i == len(todo):
            print(f"{i}/{len(todo)}, {time.time() - t:.0f} s, {len(bad)} failed", flush=True)
        time.sleep(PHOTO_GAP)
    if bad:
        raise SystemExit("Run download again for these:\n" + "\n".join(bad))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["search", "pick", "download"])
    ap.add_argument("--countries", nargs="*")
    a = ap.parse_args()
    {"search": lambda: search(a.countries), "pick": pick, "download": download}[a.step]()
