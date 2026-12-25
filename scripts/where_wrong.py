"""Where today's map goes wrong, on the tune halves only: next door, same continent, or far away? Local reading aid.

Usage: python scripts/where_wrong.py
"""

import json
from collections import Counter

import h3
import numpy as np
import pandas as pd

from astrolabe.borders import NE_RAW
from astrolabe.countries import country_name
from astrolabe.geo import haversine_km
from astrolabe.worth import load

KINDS = ["right country", "next-door country", "same continent", "another continent"]


def continents() -> dict[str, str]:
    out = {}
    for f in json.loads(NE_RAW.read_text(encoding="utf-8"))["features"]:
        p = f["properties"]
        for k in ("ISO_A2", "ISO_A2_EH", "WB_A2"):
            if len(str(p.get(k))) == 2:
                out.setdefault(p[k], p["CONTINENT"])
    return out


def main() -> None:
    cont = continents()
    for name in ("osv5m", "im2gps3k"):
        d = load(name)
        owner: dict[str, list[str]] = {}
        for c, cells in d["cells"].items():
            for x in cells:
                owner.setdefault(x, []).append(c)
        near: dict[str, set] = {}
        for x, cs in owner.items():
            around = {c for y in h3.grid_disk(x, 1) for c in owner.get(y, ())}
            for c in cs:
                near.setdefault(c, set()).update(around - {c})
        rows = []
        for m, lat, lon, true, who, g in zip(d["maps"], d["lat"], d["lon"], d["country"], d["photographer"], d["road_like"]):
            p = Counter()
            for x, v in zip(m.cells, m.probs):
                for c in owner.get(x, ()):
                    p[c] += float(v) / len(owner[x])
            order = [c for c, _ in p.most_common()]
            best = order[0]
            kind = (0 if best == true else 1 if best in near.get(true, ()) else 2 if cont.get(best) == cont.get(true) else 3)
            top = m.top
            rows.append((true, best, KINDS[kind], p[best], order.index(true) + 1 if true in order else 999,
                         float(haversine_km(lat, lon, *top)), cont.get(true, "?"), who, float(g)))
        t = pd.DataFrame(rows, columns=["true", "best", "kind", "sure", "rank", "km", "continent", "who", "road"])
        print(f"\n=== {name}: {len(t)} tune photos, {t.who.nunique()} photographers")
        print((t.kind.value_counts(normalize=True).reindex(KINDS) * 100).round(1).to_string())
        print("miss of the best hexagon:", {f"under {k} km": f"{(t.km < k).mean():.0%}" for k in (25, 100, 200, 750, 2500)})
        w = t[t.kind != KINDS[0]]
        print("when wrong: truth is 2nd", f"{(w['rank'] == 2).mean():.0%}", "in top 5", f"{(w['rank'] <= 5).mean():.0%}",
              "| median certainty", {k: round(float(x.sure.median()), 2) for k, x in t.groupby("kind")})
        print("wrong but over 80% sure:", int((w.sure > .8).sum()))
        r = t[t.kind == KINDS[0]]
        print("right country: miss over 200 km", f"{(r.km > 200).mean():.0%}", "median", round(r.km.median()))
        print(pd.crosstab(t.continent, t.kind).reindex(columns=KINDS, fill_value=0).assign(all=t.continent.value_counts()).to_string())
        print("mix-ups:", Counter(f"{country_name(a)}->{country_name(b)}" for a, b in zip(w.true, w.best)).most_common(12))
        us = t[t.true == "US"]
        print(f"US photos {len(us)}, right country {(us.best == 'US').mean():.0%}, median miss {us.km.median():.0f} km, "
              f"under 25 km {(us.km < 25).mean():.0%}, over 500 km {(us.km > 500).mean():.0%}")


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
