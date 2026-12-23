"""Which colour each country usually paints its centre and edge lines, from sources only.

Used to train our own road-line reader (docs/plan_road_lines.md). The rule is
fixed here so that no colour is picked by hand: a colour is "known" (y or w)
only if a road manual states it or two sources agree. Sources that differ, or
one that shows several colours, give "mixed". One source alone gives "single".
Our labelled photos and the test sets play no part.

Sources, all read on 2026-12-23:
  geohints   https://geohints.com/meta/lines, countries grouped by the line colours seen on street photos
  map        "Colours of Centre Line" by Ncysea, Wikimedia Commons, CC BY-SA 4.0 (one editor's map, no sources given
             by country; centre lines only)
  text       Wikipedia, "Road surface marking" (edge lines, where it names a country)
  SADC       Road Traffic Signs Manual vol. 1 ch. 7 (2012): left edge line RM4.1 yellow. It lists its member
             countries; whether each one paints by it is not stated, so it counts as one source, not as a rule.
  US         MUTCD: centre lines yellow since 1971, right edge lines white
  UY         Norma de Senalizacion Horizontal (1999): edges white; centre white, yellow where overtaking is banned

GeoHints and the map may both rest on the same street photos, so "two sources" is weaker than it sounds.

Usage: uv run python scripts/build_line_colours.py    writes src/astrolabe/line_colours.csv
"""

import csv
from collections import Counter

from astrolabe.datasets import ROOT

OUT = ROOT / "src" / "astrolabe" / "line_colours.csv"

# (edge, centre): countries. "o" is any other colour; "m" is white and yellow together.
GEOHINTS = {
    ("y", "w"): "AU BW CL SZ FR GI HU IN IE IM IL JE JO KZ LS LT MY MX ME NA NP NZ NG OM PS PT RU SG ZA ES LK CH TR AE GB",
    ("w", "w"): "AL AD AR AU AT BD BE BT BO BA BR BG CL CX HR CW CY CZ DK EG EE FO FI FR GE DE GH GI GR GL HU IS IN ID IM IT "
                "JP KZ KE XK KG LA LV LI LT LU MG MY MT MX MC MN ME NZ MK PE PH PL PT QA RO RW RE SM ST SN RS SG SK SI KR ES "
                "LK SE CH TN TR UG UA GB UY VN",
    ("w", "y"): "AL AS AR AT BO BR KH CA CL CO CR DO EC FI GR GU GT ID JP KE LB MX NZ MP NO PA PY PE PH PR QA RU RW KR ES TW TH "
                "TN TR UG US VN",
    ("y", "y"): "AU BR CL IN ID NZ MK OM RO KR TW TR AE",
    ("w", "m"): "AR FI FR JP NZ PH TR UY VN",
    ("y", "m"): "SZ",
    ("w", "o"): "NL",
    ("o", "w"): "NA ZA GB ES",
    ("o", "y"): "TW",
    ("o", "o"): "PH BR TW",
}
EU = "AT BE BG HR CY CZ DK EE FI FR DE GR HU IE IT LV LT LU MT NL PL PT RO SK SI ES SE"
MAP = {
    "y": "CA US AS PR VI MP GU MX GT BZ HN SV NI CR PA CO EC PE GY BR BM CU HT DO BB NO SJ TW CN KR VN LA KH TH PH TL JO LB AE "
         "PW FM MH KE",
    "w": "BS VE SR GF KY JM MF GP MQ AW CW BQ GL IS FO IM GG JE AD MC CH LI SM VA BA RS ME AL MK BY UA XK MD RU TR GE AM AZ KZ "
         "KG TM UZ TJ MN HK MO MM MY SG ID BN IN NP BT BD LK MV PK IR IQ SA KW BH QA OM IL NR TV VU FJ WS TO MA DZ TN EG SN GH "
         "NG ET GQ UG RW TZ ZM ZW BW NA ZA KM SC MU TT FK MG CI LR CG CD SL " + EU,
    "m": "BO PY CL AR UY KP JP AU NZ",
}
TEXT_EDGE = {"IE": "y", "IL": "y", "CA": "w", "NO": "w", "GB": "w"}
SADC_EDGE = "AO BW CD LS MU MW MZ NA SC SZ TZ ZA ZM ZW"
MANUAL = {"US": ("y", "w"), "UY": ("m", "w")}  # (centre, edge)


def verdict(manual: str, votes: list[str]) -> str:
    """y, w, mixed, single or unknown."""
    if manual:
        return "mixed" if manual == "m" else manual
    votes = [v for v in votes if v]
    if "m" in votes or len(set(votes)) > 1:
        return "mixed"
    return votes[0] if len(votes) >= 2 else "single" if votes else "unknown"


def one(colours: set[str]) -> str:
    """A source's answer: its single colour, m for several, or nothing."""
    return "" if not colours else next(iter(colours)) if len(colours) == 1 and "o" not in colours else "m"


def rows() -> list[dict]:
    centre, edge, seen = {}, {}, {}
    for (e, c), names in GEOHINTS.items():
        for n in names.split():
            edge.setdefault(n, set()).add(e)
            centre.setdefault(n, set()).add(c)
    for c, names in MAP.items():
        for n in names.split():
            assert n not in seen, n
            seen[n] = c
    out = []
    for n in sorted({*centre, *seen, *MANUAL, *TEXT_EDGE, *SADC_EDGE.split()}):
        mc, me = MANUAL.get(n, ("", ""))
        gc, ge, sadc = one(centre.get(n, set())), one(edge.get(n, set())), "y" if n in SADC_EDGE.split() else ""
        out.append({"country": n, "centre": verdict(mc, [gc, seen.get(n, "")]),
                    "edge": verdict(me, [ge, TEXT_EDGE.get(n, ""), sadc]),
                    "geohints_centre": gc, "map_centre": seen.get(n, ""), "manual_centre": mc,
                    "geohints_edge": ge, "text_edge": TEXT_EDGE.get(n, ""), "sadc_edge": sadc, "manual_edge": me})
    return out


if __name__ == "__main__":
    table = rows()
    with OUT.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, table[0], lineterminator="\n")
        w.writeheader()
        w.writerows(table)
    for k in ("centre", "edge"):
        print(k, dict(Counter(r[k] for r in table)), {c: " ".join(r["country"] for r in table if r[k] == c) for c in "yw"})
