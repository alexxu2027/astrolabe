"""Build the everyday training photos from YFCC100M: list, choose, then fetch and blur, one shard at a time.

Steps, each skipped when its output is already there:

  meta    download the 65 GB metadata database, in parts over several connections
  scan    read the 65 GB metadata database once; keep the rows whose licence, position and kind fit
  choose  count what each rule leaves, apply the caps and write the shuffled list of photos, 10,000 per shard
  tests   summarise how the test photos look, so that near-copies can be dropped
  fetch   download each shard's photos, blur faces, and write shards/NNN.tar and shards/NNN.parquet
  check   count and test what is finished, and make contact sheets

Downloaded photos stay in memory until their faces are blurred; only the blurred
copy is written. A shard's Parquet file appears last, once its tar is complete,
so the run can be stopped at any time and started again.

Usage: .venv/Scripts/python scripts/fetch_yfcc.py STEP [--workers 4] [--downloads 16] [--shards A B]
"""

import argparse
import hashlib
import json
import os
import sqlite3
import tarfile
import threading
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from io import BytesIO
from urllib.parse import unquote_plus

import duckdb
import numpy as np
import pandas as pd
import requests
from PIL import Image

from astrolabe import yfcc
from astrolabe.yfcc import HOME

META = HOME / "meta"
DB = META / "yfcc100m_dataset.sql"
DB_BYTES = 65644027904
DB_ETAG, DB_PART = "cdac6677292ef841f53c56be25c66630-7826", 8 << 20  # S3's checksum: the MD5 of each 8 MB part's MD5
ELIGIBLE = META / "eligible.parquet"
CHOSEN = META / "chosen.parquet"
TESTS = META / "test_looks.npy"
SHARDS = HOME / "shards"

SEED = 20261224
SHARD = 10_000
AGENT = {"User-Agent": "Mozilla/5.0 (dataset fetch)"}
MIN_SHORT = 150  # pixels; thinner strips are banners and extreme panoramas
MIN_CONTRAST = 6.0  # spread of grey levels (0 to 255); below this the picture is blank

# Set from the counts in candidates.parquet on 2026-12-24, before any model had seen a photo.
PER_COUNTRY = 13_500  # 5.3% of the result
PER_CELL = 1_500  # in one hexagon, about the size of a big city and its surroundings

# Faces: the search the road training photos had (640 px, also with the photo turned on its side), plus an
# upright one at 1280 px, because everyday photos are full of small faces. On 800 archive photos this found 97%
# of the faces over 12 px that the test photos' search finds, in a third of the time.
FACE_SIDES = (640,)
FACE_SIDES_UPRIGHT = (1280,)

CHUNKS = 400
TOP_ID = 15_500_000_000

_local = threading.local()


def low_priority() -> None:
    import psutil

    psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)


def write_parquet(df: pd.DataFrame, path) -> None:
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def get(url: str, headers: dict | None = None, tries: int = 7) -> bytes | None:
    """The bytes at a web address, or None if it doesn't exist. Waits longer after each failure."""
    session = _local.__dict__.setdefault("session", requests.Session())
    for n in range(tries):
        try:
            r = session.get(url, headers={**AGENT, **(headers or {})}, timeout=(20, 60))
            if r.status_code in (403, 404):
                return None
            r.raise_for_status()
            if len(r.content) != int(r.headers.get("Content-Length", len(r.content))):
                raise OSError("cut short")
            return r.content
        except (requests.RequestException, OSError):
            if n == tries - 1:
                raise
            time.sleep(min(120, 2 ** n + np.random.random()))


# --- meta --------------------------------------------------------------------

def meta(args) -> None:
    """Fetch the database in 32 MB parts. A list of finished parts is kept, so a restart goes on where it stopped."""
    META.mkdir(parents=True, exist_ok=True)
    part, listing = 32 << 20, META / "parts_done.txt"
    done = {int(x) for x in listing.read_text().split()} if listing.exists() else set()
    todo = [i for i in range(-(-DB_BYTES // part)) if i not in done]
    if not DB.exists():
        DB.touch()
    lock, t = threading.Lock(), time.time()
    with open(DB, "r+b") as f, open(listing, "a") as log, ThreadPoolExecutor(args.downloads) as ex:
        f.truncate(DB_BYTES)

        def one(i: int) -> None:
            a, b = i * part, min((i + 1) * part, DB_BYTES)
            data = get(f"{yfcc.BUCKET}/tools/etc/{DB.name}", {"Range": f"bytes={a}-{b - 1}"})
            if data is None or len(data) != b - a:
                raise OSError(f"part {i} has the wrong length")
            with lock:
                f.seek(a)
                f.write(data)
                f.flush()
                log.write(f"{i}\n")
                log.flush()

        for n, _ in enumerate(ex.map(one, todo), 1):
            if n % 50 == 0:
                print(f"meta {n}/{len(todo)} parts, {n * part / 1e6 / (time.time() - t):.0f} MB/s", flush=True)


# --- scan --------------------------------------------------------------------

def checksum_ok() -> bool:
    whole, n = hashlib.md5(), 0
    with open(DB, "rb") as f:
        while part := f.read(DB_PART):
            whole.update(hashlib.md5(part).digest())
            n += 1
    return f"{whole.hexdigest()}-{n}" == DB_ETAG


def scan_chunk(job) -> str:
    """Rows of one range of photo ids that pass the simple rules, plus counts of everything seen."""
    low_priority()
    i, lo, hi = job
    out = META / "scan" / f"{i:03d}.parquet"
    if out.exists():
        return out.name
    con = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro&immutable=1", uri=True)
    con.text_factory = lambda b: b.decode("utf-8", "replace")
    seen, rows = Counter(), []
    q = ("SELECT photoid, uid, unickname, datetaken, longitude, latitude, accuracy, pageurl, downloadurl, "
         "licensename, licenseurl, marker FROM yfcc100m_dataset WHERE photoid >= ? AND photoid < ?")
    for pid, uid, name, taken, lon, lat, acc, page, url, lname, lurl, marker in con.execute(q, (lo, hi)):
        lic = yfcc.licence_of(lname, lurl)
        acc = int(acc) if acc else -1  # empty when the photo has no position
        seen[(marker, lname, lurl, lic or "", bool(lat), acc)] += 1
        if marker == 0 and lic and lat and lon and acc >= yfcc.MIN_ACCURACY:
            rows.append((str(pid), uid, unquote_plus(name or ""), taken, float(lat), float(lon), acc, page, url, lic))
    con.close()
    df = pd.DataFrame(rows, columns=["id", "uid", "name", "taken_text", "lat", "lon", "accuracy", "page", "url", "licence"])
    df = df.astype({"lat": float, "lon": float, "accuracy": "int16"} | {c: "string" for c in
                   ("id", "uid", "name", "taken_text", "page", "url", "licence")})
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps([[*k, v] for k, v in seen.items()]), encoding="utf-8")
    os.replace(tmp, out.with_suffix(".json"))
    write_parquet(df, out)
    return out.name


def scan(args) -> None:
    if ELIGIBLE.exists():
        return
    if DB.stat().st_size != DB_BYTES:
        raise SystemExit("the metadata database isn't complete yet")
    if not (META / "checksum_ok").exists():
        if not checksum_ok():
            raise SystemExit("the metadata database doesn't match its checksum")
        (META / "checksum_ok").touch()
        print("metadata checksum matches", flush=True)
    (META / "scan").mkdir(exist_ok=True)
    edges = np.linspace(0, TOP_ID, CHUNKS).astype(np.int64).tolist() + [1 << 62]  # the last chunk takes any larger id
    jobs = [(i, a, b) for i, (a, b) in enumerate(zip(edges[:-1], edges[1:]))]
    t = time.time()
    with ProcessPoolExecutor(4) as ex:
        for n, _ in enumerate(ex.map(scan_chunk, jobs), 1):
            if n % 20 == 0:
                print(f"scan {n}/{len(jobs)}, {time.time() - t:.0f} s", flush=True)
    seen = Counter()
    for i in range(len(jobs)):
        for *k, v in json.loads((META / "scan" / f"{i:03d}.json").read_text(encoding="utf-8")):
            seen[tuple(k)] += v
    pd.DataFrame([(*k, v) for k, v in seen.items()],
                 columns=["marker", "licence_name", "licence_url", "licence", "placed", "accuracy", "n"]
                 ).to_csv(META / "seen.csv", index=False)
    tmp = ELIGIBLE.with_suffix(".tmp")
    duckdb.sql(f"COPY (SELECT * FROM read_parquet('{(META / 'scan').as_posix()}/*.parquet')) TO '{tmp.as_posix()}' (FORMAT parquet)")
    os.replace(tmp, ELIGIBLE)
    print(f"scan done: {sum(seen.values()):,} rows, {time.time() - t:.0f} s", flush=True)


# --- choose ------------------------------------------------------------------

def test_people() -> set[str]:
    """Flickr ids of everyone with a photo in Im2GPS3k, tune and test half alike."""
    from astrolabe.datasets import DATASETS
    from astrolabe.halves import photographers

    return set(photographers(pd.read_csv(DATASETS["im2gps3k"].sample)))


def candidates() -> pd.DataFrame:
    """Every usable photo after the rules that involve no choice of number, with its country and hexagon.

    The count after each rule is kept in funnel.json.
    """
    import h3

    from astrolabe.borders import Borders

    out = META / "candidates.parquet"
    if out.exists():
        return pd.read_parquet(out)
    df = pd.read_parquet(ELIGIBLE, columns=["id", "uid", "taken_text", "lat", "lon", "licence"])
    funnel = {"licence, position and kind fit": len(df)}
    df = df[yfcc.real_spot(df["lat"], df["lon"])]
    funnel["position isn't junk"] = len(df)
    df = df[~df["uid"].isin(test_people())]
    funnel["photographer not in Im2GPS3k"] = len(df)
    when = pd.to_datetime(df["taken_text"], errors="coerce", format="%Y-%m-%d %H:%M:%S.%f")
    df = df.assign(taken=(when - pd.Timestamp("1970-01-01")).dt.total_seconds(),
                   year=when.dt.year.where(when.dt.year <= 2014).astype("Int16"))  # the archive ends in 2014; later is a wrong clock
    df = yfcc.drop_bursts(df.drop(columns="taken_text"))
    funnel["repeated shots dropped"] = len(df)
    df["cell"] = [h3.latlng_to_cell(a, b, 3) for a, b in zip(df["lat"].tolist(), df["lon"].tolist())]
    # Before the slow border lookup, drop what the per-hexagon cap would drop anyway.
    df = df.sample(frac=1.0, random_state=SEED)
    df = df[df.groupby(["uid", "cell"]).cumcount() < yfcc.PER_PERSON_CELL]
    funnel["at most 5 per person per hexagon"] = len(df)
    borders = Borders()
    parts = np.array_split(np.arange(len(df)), max(1, len(df) // 20_000))
    lat, lon = df["lat"].to_numpy(), df["lon"].to_numpy()
    df["country"] = np.concatenate([borders.country_of(lat[k], lon[k], max_sea_km=20) for k in parts])
    df = df[df["country"] != ""]
    funnel["on land or within 20 km of it"] = len(df)
    df = yfcc.cap_people(df, SEED)
    funnel["at most 50 per person"] = len(df)
    (META / "funnel.json").write_text(json.dumps(funnel, indent=1), encoding="utf-8")
    write_parquet(df, out)
    return df


def choose(args) -> None:
    if CHOSEN.exists():
        return
    df = yfcc.spread(candidates(), PER_COUNTRY, PER_CELL, SEED)
    more = duckdb.sql(f"SELECT id, name, page, url, accuracy FROM read_parquet('{ELIGIBLE.as_posix()}')").df()
    df = df.merge(more, on="id", validate="one_to_one")
    df["split"] = df["uid"].map(yfcc.split_of)
    df = df.sort_values("id").sample(frac=1.0, random_state=SEED).reset_index(drop=True)  # each shard is a random sample
    df["shard"] = df.index // SHARD
    write_parquet(df, CHOSEN)
    print(f"chosen {len(df):,} photos in {df['shard'].nunique()} shards", flush=True)


# --- tests -------------------------------------------------------------------

def tests(args) -> None:
    """Only the two open test sets, and only the files their lists name."""
    from astrolabe.datasets import DATASETS

    if TESTS.exists():
        return
    paths = [ds.images / p for ds in DATASETS.values() for p in pd.read_csv(ds.sample)["path"]]

    def one(path):
        with Image.open(path) as im:
            return yfcc.look(im)

    with ThreadPoolExecutor(4) as ex:
        looks = np.array(list(ex.map(one, paths)), np.uint64)
    np.save(TESTS, looks)
    print(f"{len(looks):,} test photos summarised", flush=True)


# --- fetch -------------------------------------------------------------------

def blur_one(data: bytes | None) -> dict:
    """One downloaded photo to a blurred, clean JPEG, or the reason it can't be used."""
    from astrolabe.faces import blur_boxes, find_faces

    if data is None:
        return {"bad": "missing"}
    try:
        im = Image.open(BytesIO(data)).convert("RGB")
    except Exception:  # any broken file: counted and left out
        return {"bad": "unreadable"}
    if min(im.size) < MIN_SHORT:
        return {"bad": "too small"}
    if np.asarray(im.convert("L"), float).std() < MIN_CONTRAST:
        return {"bad": "blank"}
    looks = yfcc.look(im)
    boxes = np.concatenate([find_faces(im, long_sides=FACE_SIDES), find_faces(im, long_sides=FACE_SIDES_UPRIGHT, turned=False)])
    jpeg, w, h = yfcc.clean_jpeg(blur_boxes(im, boxes))
    return {"jpeg": jpeg, "width": w, "height": h, "faces": len(boxes), "phash": looks[0], "dhash": looks[1]}


KEEP = {"id": "id", "person": "person", "split": "split", "lat": "lat", "lon": "lon", "country": "country", "cell": "cell",
        "year": "year", "licence": "licence", "page": "page", "name": "photographer"}


def build(shard: int, rows: pd.DataFrame, pool, web, test_looks: np.ndarray) -> None:
    t = time.time()
    tar_path, out = SHARDS / f"{shard:03d}.tar", SHARDS / f"{shard:03d}.parquet"
    rows = rows.assign(person=rows["uid"].map(yfcc.person))
    blocks = [rows.iloc[a:a + 320] for a in range(0, len(rows), 320)]
    done, dropped = [], []

    def load(b):
        return [web.submit(get, yfcc.photo_url(yfcc.photo_key(u))) for u in b["url"]]

    part = tar_path.with_suffix(".tar.part")
    with tarfile.open(part, "w", format=tarfile.USTAR_FORMAT) as tar:
        coming = load(blocks[0])
        for n, b in enumerate(blocks):
            now, coming = coming, load(blocks[n + 1]) if n + 1 < len(blocks) else []
            got = list(pool.map(blur_one, [f.result() for f in now], chunksize=8))
            fine = [i for i, g in enumerate(got) if "bad" not in g]
            same = yfcc.copies(np.array([(got[i]["phash"], got[i]["dhash"]) for i in fine], np.uint64), test_looks)
            for i in np.array(fine, int)[same]:
                got[i] = {"bad": "near-copy of a test photo"}
            for r, g in zip(b.to_dict("records"), got):
                if "bad" in g:
                    dropped.append({"id": r["id"], "shard": shard, "reason": g["bad"]})
                    continue
                info = tarfile.TarInfo(f"{r['id']}.jpg")
                info.size = len(g["jpeg"])
                offset = tar.offset + tarfile.BLOCKSIZE  # the picture begins right after its one header block
                tar.addfile(info, BytesIO(g.pop("jpeg")))
                done.append({new: r[old] for old, new in KEEP.items()} | g | {"shard": shard, "offset": offset, "size": info.size})
    m, bad = pd.DataFrame(done), pd.DataFrame(dropped, columns=["id", "shard", "reason"])
    if (bad["reason"].isin(["missing", "unreadable"])).sum() > 0.1 * len(rows):
        raise RuntimeError(f"shard {shard}: too many bad downloads, {bad['reason'].value_counts().to_dict()}")
    os.replace(part, tar_path)
    write_parquet(bad, HOME / "dropped" / f"{shard:03d}.parquet")
    write_parquet(m.astype({"phash": "uint64", "dhash": "uint64", "year": "Int16"}), out)  # last: marks the shard as finished
    print(f"{time.strftime('%H:%M')} shard {shard}: {len(m):,} photos, {(m['faces'] > 0).mean():.0%} with a face, "
          f"dropped {bad['reason'].value_counts().to_dict()}, {time.time() - t:.0f} s", flush=True)


def fetch(args) -> None:
    from astrolabe.faces import find_faces

    find_faces(Image.new("RGB", (64, 64)))  # fetch the weights once, before the workers start
    for d in (SHARDS, HOME / "dropped"):
        d.mkdir(exist_ok=True)
    rows, looks = pd.read_parquet(CHOSEN), np.load(TESTS)
    low_priority()
    with ProcessPoolExecutor(args.workers, initializer=low_priority) as pool, ThreadPoolExecutor(args.downloads) as web:
        for shard, part in rows.groupby("shard"):
            if (args.shards and not args.shards[0] <= shard <= args.shards[1]) or (SHARDS / f"{shard:03d}.parquet").exists():
                continue
            build(int(shard), part, pool, web, looks)
            if not (HOME / "READY.txt").exists():
                (HOME / "READY.txt").write_text(READY, encoding="utf-8")
    print("fetch done", flush=True)


# --- check -------------------------------------------------------------------

def sheet(rows: pd.DataFrame, path, across: int = 10) -> None:
    """A contact sheet of these photos, each with its country and a number."""
    from PIL import ImageDraw

    data = yfcc.Shards(None)
    where = pd.Series(range(len(data)), index=data.rows["id"])
    page = Image.new("RGB", (across * 200, -(-len(rows) // across) * 200), "white")
    for n, r in enumerate(rows.itertuples()):
        im = data[int(where[r.id])][0]
        im.thumbnail((196, 182))
        x, y = n % across * 200, n // across * 200
        page.paste(im, (x, y + 14))
        ImageDraw.Draw(page).text((x + 2, y + 1), f"{n} {r.country} {r.lat:.2f},{r.lon:.2f}", fill="black")
    page.save(path, quality=90)


def check(args) -> None:
    """Counts and tests on whatever is finished. Prints counts only; lists stay under M:/astrolabe/yfcc/check."""
    out = HOME / "check"
    out.mkdir(exist_ok=True)
    data = yfcc.Shards(None)
    m = data.rows
    drop = pd.concat([pd.read_parquet(f) for f in sorted((HOME / "dropped").glob("*.parquet"))])
    print(f"{m['shard'].nunique()} shards, {len(m):,} photos, {m['person'].nunique():,} photographers, "
          f"{m['cell'].nunique():,} hexagons, {m['country'].nunique()} countries")
    print("dropped while fetching:", drop["reason"].value_counts().to_dict())
    print("split:", m["split"].value_counts().to_dict())
    print("photographers per split:", m.groupby("split")["person"].nunique().to_dict())
    print("licence:", m["licence"].value_counts().to_dict())
    print("largest countries:", (m["country"].value_counts(normalize=True).head(15) * 100).round(2).to_dict())
    m["country"].value_counts().to_csv(out / "countries.csv")
    print("countries with fewer than 100 photos:", int((m["country"].value_counts() < 100).sum()))
    print("year:", m["year"].value_counts(dropna=False).sort_index().to_dict())
    print("photos with a face:", round(float((m["faces"] > 0).mean()), 3))
    tests = {yfcc.person(u) for u in test_people()}
    print("photographers in more than one split:", int((m.groupby("person")["split"].nunique() > 1).sum()))
    print("photographers also in Im2GPS3k:", int(m["person"].isin(tests).sum()))
    print("repeated ids:", int(m["id"].duplicated().sum()))
    print("most per photographer:", int(m["person"].value_counts().max()),
          "and per hexagon:", int(m.groupby(["person", "cell"]).size().max()))
    looks = m[["phash", "dhash"]].to_numpy(np.uint64)
    print("near-copies of a test photo left:", int(yfcc.copies(looks, np.load(TESTS)).sum()))
    train, rest = (m["split"] == "train").to_numpy(), (m["split"] != "train").to_numpy()
    twin = yfcc.copies(looks[train], looks[rest], max_bits=(4, 4))
    m.loc[train, ["id"]][twin].to_parquet(out / "train_twins.parquet", index=False)
    print("train photos that look the same as a val or dev photo:", int(twin.sum()), "(listed in check/train_twins.parquet)")
    bad, tagged = 0, 0
    for i in np.random.default_rng(0).choice(len(m), min(3000, len(m)), replace=False):
        try:
            with Image.open(BytesIO(data.bytes(int(i)))) as im:
                im.load()
                tagged += bool(im.getexif()) or "comment" in im.info or "icc_profile" in im.info
                bad += im.size != (m["width"].iat[i], m["height"].iat[i])
        except Exception:
            bad += 1
    print(f"of 3,000 saved photos read back, {bad} are broken and {tagged} carry any metadata")
    sheet(m.sample(60, random_state=1), out / "sheet_random.jpg")
    sheet(m[m["faces"] > 0].sample(40, random_state=2), out / "sheet_faces.jpg")


READY = """The first shard of everyday photos is ready. More follow while the job runs.

shards/NNN.tar      plain, uncompressed tar of JPEGs named <id>.jpg, longest side at most 500 px, faces already blurred
shards/NNN.parquet  one row per photo in that tar; it appears only when the tar is complete, so list these files
  columns: id, person (stand-in for the photographer), split (train / val / dev, by photographer), lat, lon, country (ISO),
           cell (H3 resolution 3), year (taken; may be empty), licence, page and photographer (for credit),
           width, height, faces, phash, dhash, shard, offset, size
The JPEG is the `size` bytes at `offset` in the tar, so it can be read without unpacking.
Every shard is a random sample of the whole selection. Train on split == "train" only; choose on val; leave dev alone.
In Python: from astrolabe.yfcc import Shards; train = Shards("train"); im, row = train[0]; train.rows has all labels.
"""


if __name__ == "__main__":
    steps = {"meta": meta, "scan": scan, "choose": choose, "tests": tests, "fetch": fetch, "check": check}
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=list(steps))
    ap.add_argument("--downloads", type=int, default=16, help="parallel downloads")
    ap.add_argument("--workers", type=int, default=4, help="processes that find and blur faces")
    ap.add_argument("--shards", type=int, nargs=2, default=None, help="only shards from A to B")
    args = ap.parse_args()
    steps[args.step](args)
