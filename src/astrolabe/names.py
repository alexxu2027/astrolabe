"""Names read in a photo, looked up in a list of the world's shops, sights and towns on this PC.

1. `kept`: a name counts only if a second reading, of enlarged pieces of the photo, finds its words again.
2. `lookup`: the places that carry the name, or whose name starts with it.
3. `clue`: how common the name is among the places of each hexagon. A name found everywhere says nothing; one found in a
   single town points to it. A share always stays spread over the world, because the shop may be missing from the list.

Text in a photo is data: it is only ever compared with names.
"""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

import h3
import numpy as np
import pandas as pd

from .hexmap import Base, HexMap
from .trainset import BIG

LIST = BIG / "names" / "list"
KINDS = ("business", "logo", "street", "place", "other")
LOOKED_UP = ("business", "logo", "place")  # street names are not in the list

# The same rule for the list and for the photo: no case, accents, apostrophes or punctuation.
KEY_SQL = r"""CREATE OR REPLACE MACRO key_of(x) AS trim(regexp_replace(regexp_replace(
    lower(strip_accents(x)), '[''’`´]', '', 'g'), '[^\p{L}\p{M}\p{N}]+', ' ', 'g'))"""


def connect():
    import duckdb

    con = duckdb.connect()
    con.execute("SET threads=4; SET memory_limit='4GB'")
    con.execute(KEY_SQL)
    return con


# ---------- which names count ----------

def words(text: str) -> list[str]:
    """Words without case, accents and punctuation. Writing without spaces (Chinese, Japanese, Thai) is one word."""
    s = "".join(c for c in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(c))
    s = unicodedata.normalize("NFKC", re.sub(r"['’`´]", "", s))
    return re.findall(r"\w+", s.replace("_", " "))


def _apart(a: str, b: str, most: int) -> bool:
    """Whether a and b differ by more than `most` letters (added, dropped or changed)."""
    if abs(len(a) - len(b)) > most:
        return True
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        new = [i]
        for j, y in enumerate(b, 1):
            new.append(min(row[j] + 1, new[-1] + 1, row[j - 1] + (x != y)))
        row = new
    return row[-1] > most


def found_again(name: str, second: list[str]) -> bool:
    """Every word of the name is in the second reading, give or take one letter in words of 5 and two in words of 9."""
    seen = {w for text in second for w in words(text)}
    joined = "".join(w for text in second for w in words(text))
    mine = words(name)

    def ok(w: str) -> bool:
        if w in seen or (not w.isascii() and len(w) >= 2 and w in joined):
            return True
        most = 2 if len(w) >= 9 else 1 if len(w) >= 5 else 0
        return most > 0 and any(not _apart(w, s, most) for s in seen)

    return bool(mine) and all(map(ok, mine))


def items(text: str) -> list[tuple[str, str]]:
    """(kind, name) for each line of the first reading. A name listed twice is kept under its first kind."""
    out: dict[str, tuple[str, str]] = {}
    for line in text.splitlines():
        kind, _, name = line.partition(":")
        kind, name = kind.strip().lower(), name.strip()
        if kind in KINDS and name.lower() not in ("", "none", "n/a") and re.search(r"[^\W\d_]{2}", name):
            out.setdefault(" ".join(words(name)), (kind, name))
    return list(out.values())


def kept(first: str, second: list[str]) -> list[tuple[str, str]]:
    return [(k, n) for k, n in items(first) if k in LOOKED_UP and found_again(n, second)]


# ---------- looking them up ----------

def lookup(names: list[str], con=None) -> pd.DataFrame:
    """asked, how ('exact' or 'starts'), name, lat, lon, country, kind, source: every place that matches each name."""
    con = con or connect()
    file, out = (LIST / "names.parquet").as_posix(), []
    for name in sorted(set(names)):
        k = con.execute("SELECT key_of(?)", [name]).fetchone()[0]
        if len(k) < 2:
            continue
        # The list is sorted by key, and '!' comes right after the space: this range is the key and "key something".
        d = con.execute(f"""SELECT CASE WHEN key = $k THEN 'exact' ELSE 'starts' END AS how, name, lat, lon, country, kind, source
                            FROM read_parquet('{file}') WHERE key >= $k AND key < $k || '!'""", {"k": k}).df()
        d.insert(0, "asked", name)
        out.append(d)
    cols = ["asked", "how", "name", "lat", "lon", "country", "kind", "source"]
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=cols)


@lru_cache(maxsize=1)
def counts() -> pd.DataFrame:
    """Places per hexagon and source."""
    return pd.read_parquet(LIST.parent / "counts.parquet").set_index("cell")


def plain_word(name: str) -> bool:
    """One short or everyday word ("Cafe", "Next"): too little to match the beginning of longer names."""
    from .textclues import _common_word

    w = words(name)
    return len(w) == 1 and (len(w[0]) < (5 if w[0].isascii() else 2) or _common_word(w[0]))


def matches(name: str, found: pd.DataFrame, longer: bool) -> pd.DataFrame:
    """The places that count for this name. `longer` also takes places whose name goes on after it."""
    m = found[found["asked"] == name]
    return m if longer and not plain_word(name) else m[m["how"] == "exact"]


def commonness(places: pd.DataFrame, few: float, near: float = 0.0) -> dict[str, float]:
    """Hexagon -> how common the name is among its places. Hexagons without a match are left out (they have 0).

    `few` places are added everywhere, so that one match in an empty hexagon doesn't count as a town full of them.
    `near`: the share of each match that goes to the six hexagons around it, for signs that name a place further on.
    """
    out: dict[str, float] = {}
    cells, n = np.unique([h3.latlng_to_cell(a, b, 3) for a, b in zip(places["lat"], places["lon"])], return_counts=True)
    total = counts().sum(axis=1).reindex(cells).fillna(0).to_numpy(float)
    for c, v in zip(cells.tolist(), n / (total + few)):
        out[c] = out.get(c, 0.0) + (1 - near) * v
        ring = [x for x in h3.grid_disk(c, 1) if x != c] if near else []
        for x in ring:
            out[x] = out.get(x, 0.0) + near * v / len(ring)
    return out


def clue_map(per_name: list[dict[str, float]], spread: float, base: Base) -> HexMap | None:
    """The photo's map from the names that were found, or None if none was.

    Each name says of every hexagon how much more likely the photo is there than anywhere: a share `spread` says
    nothing (the shop may be closed, or the name on a T-shirt), the rest follows how common the name is. Names multiply.
    """
    per_name = [d for d in per_name if d]
    if not per_name:
        return None
    cells = np.array(sorted(set().union(*per_name)))
    b = base.values(cells)
    times = np.ones(len(cells))
    for d in per_name:
        v = np.array([d.get(c, 0.0) for c in cells])
        times *= spread + (1 - spread) * v / v.sum() / b
    rest = spread ** len(per_name)
    p = b * (times - rest)
    total = p.sum() + rest
    p, back = p / total, rest / total
    order = np.argsort(-(p + back * b), kind="stable")
    return HexMap(res=base.res, cells=cells[order], probs=p[order], background=float(back), base=base)
