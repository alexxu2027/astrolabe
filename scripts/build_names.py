"""Turn the downloaded map data into one list that can be searched by name: M:/astrolabe/names/list/*.parquet.

One row per name and place: key (the name without case, accents and punctuation), the name as written, latitude,
longitude, country, kind, and where it came from (`place`: Overture, `town` or `sight`: GeoNames). It is sorted by key,
so looking up a name reads only a small part of it. Contact details in the source are not copied.
Also writes counts.parquet: how many names of each source lie in each hexagon, and the regions (countries and states).

Usage: python scripts/build_names.py
"""

import sys
import time
import zipfile

import duckdb
import h3
import pandas as pd
from fetch_names import NAMES, RELEASE

from astrolabe.names import KEY_SQL, LIST

GEO = NAMES / "geonames"


def count(con) -> None:
    """Names per hexagon and source. Counted in squares of about 5 km first: one step for each of 130 million rows is slow."""
    n = con.execute(f"""
        SELECT round(lat * 20) / 20 AS lat, round(lon * 20) / 20 AS lon, source, count(*) AS n
        FROM '{(LIST / "names.parquet").as_posix()}' WHERE lat IS NOT NULL AND lon IS NOT NULL GROUP BY ALL
    """).df()
    print(f"{len(n):,} squares", flush=True)
    n["cell"] = [h3.latlng_to_cell(a, b, 3) for a, b in zip(n["lat"].clip(-90, 90), n["lon"])]
    c = n.groupby(["cell", "source"])["n"].sum().unstack(fill_value=0).reset_index()
    c.to_parquet(LIST.parent / "counts.parquet")
    print(f"{len(c):,} hexagons", flush=True)


def views(con) -> None:
    text = "sep='\t', header=false, quote='', escape='', all_varchar=true, null_padding=true, strict_mode=false"
    con.execute(f"""
        CREATE VIEW overture AS
        SELECT names.primary AS name, map_values(names.common) AS other, (bbox.ymin + bbox.ymax) / 2 AS lat,
               (bbox.xmin + bbox.xmax) / 2 AS lon, addresses[1].country AS country, basic_category AS kind, confidence
        FROM read_parquet('{(NAMES / "overture" / RELEASE).as_posix()}/*.parquet');
        CREATE VIEW geo AS
        SELECT column00 AS id, column01 AS name, column04::DOUBLE AS lat, column05::DOUBLE AS lon, column06 AS class,
               column07 AS kind, column08 AS country,
               column10 AS part
        FROM read_csv('{(GEO / "allCountries.txt").as_posix()}', {text})
        WHERE column06 IN ('P', 'A', 'L', 'S', 'T', 'H', 'V');
        CREATE VIEW alt AS
        SELECT column1 AS id, column3 AS name FROM read_csv('{(GEO / "alternateNamesV2.txt").as_posix()}', {text})
        WHERE coalesce(column2, '') NOT IN ('link', 'wkdt', 'post', 'iata', 'icao', 'faac', 'unlc', 'phon', 'piny');
    """)


def regions(con) -> None:
    """Names of countries and their largest divisions, and the hexagons of each: those with a listed town or sight."""
    home = LIST.parent.as_posix()
    con.execute(f"""
        COPY (SELECT DISTINCT key_of(n.name) AS key, g.country, CASE WHEN g.kind = 'ADM1' THEN g.part ELSE '' END AS part
              FROM (SELECT id, name FROM geo UNION SELECT id, name FROM alt) n
              JOIN (SELECT * FROM geo WHERE class = 'A' AND (kind = 'ADM1' OR kind LIKE 'PCL%') AND kind <> 'PCLH') g USING (id)
        ) TO '{home}/region_names.parquet' (FORMAT parquet)
    """)
    d = con.execute("""SELECT DISTINCT country, coalesce(part, '') AS part, round(lat * 5) / 5 AS lat, round(lon * 5) / 5 AS lon
                       FROM geo WHERE country IS NOT NULL AND class <> 'A' AND lat IS NOT NULL AND lon IS NOT NULL""").df()
    d["cell"] = [h3.latlng_to_cell(a, b, 3) for a, b in zip(d["lat"].clip(-90, 90), d["lon"])]
    both = pd.concat([d[["country", "part", "cell"]], d[["country", "cell"]].assign(part="")]).drop_duplicates()
    both.to_parquet(f"{home}/region_cells.parquet")
    print(f"{len(both.drop_duplicates(['country', 'part'])):,} regions", flush=True)


def main() -> int:
    t0 = time.time()
    for z in ("allCountries", "alternateNamesV2"):
        if not (GEO / f"{z}.txt").exists():
            with zipfile.ZipFile(GEO / f"{z}.zip") as f:
                f.extract(f"{z}.txt", GEO)
    con = duckdb.connect()
    con.execute(f"SET threads=5; SET memory_limit='7GB'; SET preserve_insertion_order=false; "
                f"SET temp_directory='{(NAMES / 'tmp').as_posix()}'")
    con.execute(KEY_SQL)
    views(con)
    LIST.mkdir(parents=True, exist_ok=True)
    con.execute(f"""
        COPY (
            SELECT DISTINCT key, name, lat, lon, country, kind, source FROM (
                SELECT key_of(name) AS key, name, lat, lon, country, kind, 'place' AS source
                FROM (SELECT unnest(list_distinct(list_prepend(name, coalesce(other, [])))) AS name, lat, lon, country, kind
                      FROM overture)
                UNION ALL
                SELECT key_of(n.name), n.name, g.lat, g.lon, g.country, g.kind,
                       CASE WHEN g.class IN ('P', 'A') THEN 'town' ELSE 'sight' END
                FROM (SELECT id, name FROM geo UNION SELECT id, name FROM alt) n JOIN geo g USING (id)
            ) WHERE length(key) >= 2 ORDER BY key
        ) TO '{(LIST / "names.parquet").as_posix()}' (FORMAT parquet, COMPRESSION zstd, ROW_GROUP_SIZE 100000)
    """)
    print(f"list written after {time.time() - t0:.0f} s", flush=True)
    count(con)
    regions(con)
    rows = con.execute(f"SELECT source, count(*), count(DISTINCT key) FROM '{(LIST / 'names.parquet').as_posix()}' GROUP BY 1").fetchall()
    print(rows, f"{time.time() - t0:.0f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
