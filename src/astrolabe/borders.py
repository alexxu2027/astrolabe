"""Country borders, and which H3 cells belong to which country.

Source: Natural Earth 1:10m admin-0 countries (public domain), downloaded by
scripts/build_borders.py. Two adjustments make its codes match the OSV-5M
labels that our ground truth uses:

- Natural Earth folds some territories into their parent (Reunion and the
  other French overseas regions into France, Svalbard into Norway, Christmas
  Island into Australia, the Caribbean Netherlands into the Netherlands).
  OSV-5M labels them separately. A separate land piece of a country takes the
  majority OSV-5M label of the test images inside it, but only when that
  label is a code Natural Earth lacks, so those territories get their own
  codes without a hand-made list.

OSV-5M's own labels follow the nearest named place, so near borders they can
disagree with the real line (a "Yemen" photo at 53.1 E is in Oman). For that
reason OSV-5M scoring keeps its own labelling rule; these borders label the
Im2GPS3k photos and drive the cell tables.
- A few features have no ISO code (Somaliland, Northern Cyprus, ...). They
  get the majority OSV-5M label inside them, or else their sovereign's code.

The result is saved as data/natural_earth/countries.geojson, one feature per
land piece with a "code" property, and read by Borders.
"""

from __future__ import annotations

import json
from collections import Counter
from functools import cached_property
from pathlib import Path

import h3
import numpy as np
import shapely
from shapely.geometry import mapping, shape

ROOT = Path(__file__).resolve().parents[2]
NE_DIR = ROOT / "data" / "natural_earth"
NE_RAW = NE_DIR / "ne_10m_admin_0_countries.geojson"
COUNTRIES = NE_DIR / "countries.geojson"

# Sovereign name -> ISO code, for the few uncoded features with no OSV-5M images inside.
_SOVEREIGN_FALLBACK = {"Somaliland": "SO", "Northern Cyprus": "CY", "Cyprus": "CY", "United Kingdom": "GB",
                       "United States of America": "US", "India": "IN", "Argentina": "AR", "Sudan": "SD",
                       "China": "CN", "Colombia": "CO", "Philippines": "PH"}


def _iso(props: dict) -> str:
    for k in ("ISO_A2_EH", "ISO_A2"):
        v = props.get(k, "-99")
        if v and v != "-99":
            return v
    return _SOVEREIGN_FALLBACK.get(props.get("SOVEREIGNT", ""), "-99")


def build(osv_labels_csv: Path) -> dict:
    """Split Natural Earth countries into land pieces and give each an OSV-5M-style code."""
    import pandas as pd

    raw = json.loads(NE_RAW.read_text(encoding="utf-8"))
    osv = pd.read_csv(osv_labels_csv, usecols=["latitude", "longitude", "country"]).dropna()
    pts = shapely.points(osv["longitude"].to_numpy(), osv["latitude"].to_numpy())
    labels = osv["country"].to_numpy()
    tree = shapely.STRtree(pts)

    # Only codes Natural Earth lacks can take over a land piece. OSV-5M labels
    # are noisy near borders (they follow the nearest named place), so without
    # this rule a piece of Indonesia became "Singapore" and part of the
    # Turks and Caicos became "Bahamas".
    ne_codes = {_iso(f["properties"]) for f in raw["features"]}

    from .geo import haversine_km

    feats, changes = [], Counter()
    for f in raw["features"]:
        base = _iso(f["properties"])
        geom = shape(f["geometry"])
        pieces = list(geom.geoms) if geom.geom_type == "MultiPolygon" else [geom]
        codes, has_images = [], []
        for poly in pieces:
            inside = tree.query(poly, predicate="contains")
            code = base
            if len(inside):
                top, n = Counter(labels[inside]).most_common(1)[0]
                # A territory Natural Earth lacks needs only a majority (some have
                # just a few test photos, e.g. Bonaire); an uncoded feature such
                # as Somaliland needs at least 3 photos.
                if top != base and n > 0.5 * len(inside) and (top not in ne_codes or (base == "-99" and n >= 3)):
                    code = top
            codes.append(code)
            has_images.append(len(inside) > 0)
        # A piece with no photos follows a relabelled sibling within 200 km
        # (Sint Eustatius has none; Saba next to it is labelled BQ).
        cents = [p.representative_point() for p in pieces]
        moved = [i for i, c in enumerate(codes) if c != base]
        for i in range(len(pieces)):
            if has_images[i] or not moved:
                continue
            d = [float(haversine_km(cents[i].y, cents[i].x, cents[j].y, cents[j].x)) for j in moved]
            if min(d) <= 200:
                codes[i] = codes[moved[int(np.argmin(d))]]
        for poly, code in zip(pieces, codes):
            if code != base:
                changes[(base, code)] += 1
            if code == "-99":
                continue  # uninhabited uncoded scraps (reefs, a glacier): treated as sea
            feats.append({"type": "Feature", "properties": {"code": code, "name": f["properties"]["NAME"]},
                          "geometry": mapping(poly)})
    COUNTRIES.write_text(json.dumps({"type": "FeatureCollection", "features": feats}), encoding="utf-8")
    return {f"{a}->{b}": n for (a, b), n in sorted(changes.items())}


def outlines() -> list:
    """Coarse country outlines for the globe: [lon, lat, lon, lat, ...] per piece, small islands left out."""
    out = []
    for f in json.loads(COUNTRIES.read_text(encoding="utf-8"))["features"]:
        g = shape(f["geometry"])
        if g.area < 0.15:
            continue
        g = g.simplify(0.25)
        for p in getattr(g, "geoms", [g]):
            if len(p.exterior.coords) > 3:
                out.append(np.round(np.array(p.exterior.coords)[:, :2], 1).ravel().tolist())
    return out


class Borders:
    """Point-in-country lookups and country <-> H3 cell tables."""

    def __init__(self, path: Path = COUNTRIES):
        if not path.exists():
            raise FileNotFoundError("Run scripts/build_borders.py first.")
        feats = json.loads(path.read_text(encoding="utf-8"))["features"]
        self.codes = np.array([f["properties"]["code"] for f in feats])
        self.geoms = np.array([shape(f["geometry"]) for f in feats], dtype=object)
        self._tree = shapely.STRtree(self.geoms)

    def country_of(self, lats, lons, max_sea_km: float | None = None) -> np.ndarray:
        """ISO code of the country containing each point.

        A point in no country (at sea, or on a coast the 1:10m outline misses)
        gets the nearest country, unless max_sea_km is set and it is farther
        than that, in which case it gets "" (sea).
        """
        lats, lons = np.atleast_1d(np.asarray(lats, float)), np.atleast_1d(np.asarray(lons, float))
        pts = shapely.points(lons, lats)
        out = np.full(len(pts), "", dtype=object)
        pi, gi = self._tree.query(pts, predicate="within")
        out[pi] = self.codes[gi]
        miss = np.flatnonzero(out == "")
        if miss.size:
            near = self._tree.query_nearest(pts[miss], all_matches=False, return_distance=True)
            (qi, gi), dist_deg = near
            codes = self.codes[gi]
            if max_sea_km is not None:
                codes = np.where(dist_deg * 111.0 <= max_sea_km, codes, "")  # degrees -> km, roughly
            out[miss[qi]] = codes
        return out.astype(str)

    def cells(self, res: int) -> dict[str, set[str]]:
        """Country code -> every H3 cell that overlaps any of its land (small islands included)."""
        cache = NE_DIR / f"cells_res{res}.json"
        if cache.exists():
            return {k: set(v) for k, v in json.loads(cache.read_text(encoding="utf-8")).items()}
        out: dict[str, set[str]] = {}
        for code, geom in zip(self.codes, self.geoms):
            shp = h3.geo_to_h3shape(mapping(geom))
            got = set(h3.h3shape_to_cells_experimental(shp, res, contain="overlap"))
            if not got:  # tinier than any test h3 makes: use the cell under it
                p = geom.representative_point()
                got = {h3.latlng_to_cell(p.y, p.x, res)}
            out.setdefault(code, set()).update(got)
        cache.write_text(json.dumps({k: sorted(v) for k, v in out.items()}), encoding="utf-8")
        return out

    @cached_property
    def land_cells_res3(self) -> frozenset[str]:
        return frozenset().union(*self.cells(3).values())
