"""A plain-English "why" for one photo's fused answer.

Built from fusion.explain (each source's exact push for the answer's hexagon)
and each source's own top country. Confidence words follow the measured
calibration (results/fusion_comparison.md, test halves): when the fused map
gives a country at least 80% it was right 93% (road) to 96% (everyday) of
the time; below 50% it is wrong more often than not, so the answer says it
is unsure instead of pretending (Alex's decision: say so rather than force a guess).
"""

from __future__ import annotations

import numpy as np

from .calibrate import corrected
from .countries import country_name
from .fusion import CountryTable, Stack, explain, fuse

SHORT = {"plonk": "PLONK (road-trained)", "plonk_yfcc": "PLONK (Flickr-trained)",
         "osv5m_baseline": "the OSV-5M model", "geoclip": "GeoCLIP", "streetclip": "StreetCLIP's country guess",
         "script": "the writing system in the photo", "language": "the language of the text",
         "web_phone": "a web address or phone code", "place": "a place name in the text",
         "drive_side": "the side of the road people drive on"}
SCRIPT_NAMES = {"Cyrl": "Cyrillic", "Arab": "Arabic", "Hebr": "Hebrew", "Grek": "Greek", "Deva": "Devanagari",
                "Beng": "Bengali", "Thai": "Thai", "Hani": "Chinese characters", "Kana": "Japanese",
                "Hang": "Korean", "Telu": "Telugu", "Knda": "Kannada", "Taml": "Tamil", "Geor": "Georgian",
                "Armn": "Armenian", "Ethi": "Ethiopic", "Khmr": "Khmer", "Laoo": "Lao", "Mymr": "Burmese",
                "Sinh": "Sinhala", "Guru": "Gurmukhi", "Gujr": "Gujarati", "Mlym": "Malayalam"}

CONFIDENT, FAIRLY_SURE = 0.8, 0.5  # for the map's own confidence
CONFIDENT_CORRECTED, FAIRLY_SURE_CORRECTED = 0.9, 0.7  # for the corrected one (scripts/confidence.py); Alex to confirm
SIDE_SURE = 0.8  # mention the driving side only when the model is at least this sure
PUSH_FOR, PUSH_AGAINST = 0.5, -0.3  # pushes are in natural-log units: 0.5 is ~1.6x, -0.3 is ~0.74x


def confidence_word(p: float, is_corrected: bool = False) -> str:
    high, mid = (CONFIDENT_CORRECTED, FAIRLY_SURE_CORRECTED) if is_corrected else (CONFIDENT, FAIRLY_SURE)
    return "confident" if p >= high else "fairly sure" if p >= mid else "unsure"


def _join(items: list[str]) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " and " + items[-1]


def explain_photo(st: Stack, weights, table: CountryTable, g: float, sources: list[str],
                  text: dict | None = None, correction: dict | None = None) -> dict:
    """Everything the page shows about why: the line, plus the parts it was built from.

    `correction` is the "model" in results/confidence.json; without it the map's own confidence is shown.
    """
    w = np.asarray(weights, float)
    fm = fuse(st, w)
    top_cell = str(fm.cells[0])
    country, conf = table.top(fm)
    push = explain(st, w, top_cell)
    parts = []
    for k, name in enumerate(sources):
        if st.active is not None and not st.active[k]:
            continue
        wk = np.zeros(len(sources))
        wk[k] = 1.0
        own, own_p = table.top(fuse(st, wk))
        parts.append({"source": name, "weight": float(w[k]), "push": float(push[k]), "own": own, "own_p": own_p})

    if correction:
        conf = float(corrected(conf, g, correction))
    word = confidence_word(conf, bool(correction))
    name = country_name(country)
    if word == "unsure":
        first = f"Not sure. Best guess {name} ({conf:.0%}), but the evidence is thin or split."
    else:
        first = f"{word.capitalize()}: {name} ({conf:.0%})."
    if g >= 0.7:
        kind = "Looks like a road photo, so the road-trained models count most."
    elif g <= 0.3:
        kind = "Looks like an everyday photo, so the models trained on people's photos count most."
    else:
        kind = "Could be a road photo or an everyday one, so both kinds of model count."
    sentences = [first, kind]

    # Who pushed for the answer, strongest first (only sources the recipe actually uses).
    used = [p for p in parts if p["weight"] >= 0.05]
    pro = sorted([p for p in used if p["push"] >= PUSH_FOR], key=lambda p: -p["push"])
    if pro:
        sentences.append("Main support: " + _join([SHORT[p["source"]] for p in pro[:3]]) + ".")
    # Text that was read, said plainly.
    if text:
        bits = []
        if text.get("script"):
            bits.append(SCRIPT_NAMES.get(text["script"]["code"], text["script"]["code"]) + " writing")
        if text.get("language"):
            bits.append(f"text in {text['language']['code']}")
        if text.get("place"):
            bits.append("the name " + _join([f'"{n}"' for n in text["place"]["names"][:2]]))
        if text.get("web_phone"):
            bits.append("a web or phone code for " + _join([country_name(c) for c in text["web_phone"]["codes"]]))
        if bits:
            sentences.append("Text in the photo: " + _join(bits) + ".")
    side = (text or {}).get("drive_side")
    if side and max(side["p_left"], 1 - side["p_left"]) >= SIDE_SURE and any(p["source"] == "drive_side" for p in used):
        p = max(side["p_left"], 1 - side["p_left"])
        sentences.append(f"Traffic seems to drive on the {'left' if side['p_left'] > 0.5 else 'right'} ({p:.0%} sure).")
    # Other views: a used source whose own pick was another country (it may still have backed this
    # area, e.g. a border region), or that argued against the answer outright.
    other = [p for p in used if p["source"] != "drive_side"
             and ((p["own"] != country and p["own_p"] >= 0.3) or p["push"] <= PUSH_AGAINST)]
    other = sorted(other, key=lambda p: (p["push"], -p["weight"]))[:2]
    if other:
        sentences.append("Other views: " + _join([
            f"{SHORT[p['source']]} leaned towards {country_name(p['own'])}" if p["own"] != country
            else f"{SHORT[p['source']]} argued against this area" for p in other]) + ".")
    return {"line": " ".join(sentences), "country": country, "conf": conf, "word": word, "road_like": g,
            "parts": parts, "top_cell": top_cell}
