"""Text clues: turn text read from a photo into country (or place) clues.

Every clue here is a *likelihood*: how likely it would be to see this text in
each country, not a guess of the country. Fusion multiplies it with the
image models' maps, so the models' own opinion is not counted twice, and a
weak clue (text that could be anywhere) barely changes anything.

Clues:
  script     the dominant non-Latin writing system (Cyrillic, Thai, Hangul...).
             Latin alone is not a clue: brand names and English are everywhere.
  language   the language of longer Latin-script text (lingua), when confident.
  web_phone  country web endings (.de, .com.br) and international phone
             prefixes (+49). Vanity endings (.co, .io, .tv...) are ignored.
  place      town names from GeoNames matched as whole capitalised words.

Country tables come from published data, not hand lists: language and script
use per country from Unicode CLDR (through `babel`), phone prefixes from
`phonenumbers`, towns from GeoNames cities15000 (CC BY 4.0).

A clue that doesn't fire returns None, which fusion treats as a flat map (no effect).
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GEONAMES = ROOT / "data" / "geonames" / "cities15000.txt"

MIN_CONF = 0.5  # OCR reading confidence needed for a text box to count

# Watermarks stamped on photos by street-capture apps (seen in OSV-5M: "Fotot är insamlat
# av Motormännen (www.motormannen.se) med Roadroids app"). They reveal the test set's
# source, not the place, and real uploads won't have them, so boxes containing them are dropped.
CAPTURE_WATERMARKS = ("motormannen", "motormännen", "roadroid", "insamlat", "mapillary", "kartaview", "openstreetcam")

# Unicode character-name prefixes -> ISO 15924 script codes. Han characters are
# "Hani"; kana mark Japanese; Hangul marks Korean.
_SCRIPT_PREFIX = [
    ("LATIN", "Latn"), ("CYRILLIC", "Cyrl"), ("GREEK", "Grek"), ("ARABIC", "Arab"), ("HEBREW", "Hebr"),
    ("DEVANAGARI", "Deva"), ("BENGALI", "Beng"), ("GURMUKHI", "Guru"), ("GUJARATI", "Gujr"), ("ORIYA", "Orya"),
    ("TAMIL", "Taml"), ("TELUGU", "Telu"), ("KANNADA", "Knda"), ("MALAYALAM", "Mlym"), ("SINHALA", "Sinh"),
    ("THAI", "Thai"), ("LAO", "Laoo"), ("KHMER", "Khmr"), ("MYANMAR", "Mymr"), ("GEORGIAN", "Geor"),
    ("ARMENIAN", "Armn"), ("ETHIOPIC", "Ethi"), ("HANGUL", "Hang"), ("HIRAGANA", "Kana"), ("KATAKANA", "Kana"),
    ("CJK UNIFIED IDEOGRAPH", "Hani"), ("CJK COMPATIBILITY IDEOGRAPH", "Hani"), ("TIBETAN", "Tibt"),
    ("MONGOLIAN", "Mong"), ("THAANA", "Thaa"), ("TIFINAGH", "Tfng"),
]

# What each detected script says about the languages that write it (CLDR script codes).
# Kana means Japanese; Hangul means Korean; Han alone could be Chinese or Japanese.
_SCRIPT_TO_CLDR = {"Kana": {"Jpan"}, "Hang": {"Kore", "Hang"}, "Hani": {"Hans", "Hant", "Jpan", "Hani"}}

VANITY_TLDS = {"co", "io", "tv", "me", "ai", "fm", "am", "ly", "to", "cc", "ws", "gg", "sh", "is", "it", "in",
               "app", "nu", "la", "tk", "ml", "ga", "cf", "gq", "eu", "su", "ac", "st", "vc", "gl", "id", "md",
               "do", "so", "re", "be", "us", "ag", "pw", "cd"}
# Some of these (.it, .in, .be, .us, .is, .do, .id) are real countries but also common
# English words or abbreviations that OCR finds after a dot ("go.to", "log.in"), so they
# are left out: a missed clue costs little, a false one can mislead.
_TLD_TO_ISO = {"uk": "GB"}
_DOMAIN = re.compile(r"(?:www\.)?[a-z0-9][a-z0-9-]{1,}\.(?:(?:com?|org|net|gov|edu|ac|or|ne|go)\.)?([a-z]{2})(?![a-z0-9])")
_PHONE = re.compile(r"\+\s?(\d{1,3})[\s().-]{0,2}\d")


def char_script(ch: str) -> str | None:
    try:
        name = unicodedata.name(ch)
    except ValueError:
        return None
    for prefix, code in _SCRIPT_PREFIX:
        if name.startswith(prefix):
            return code
    return None


# Letters that look like Latin ones. OCR readers for these scripts also read
# Latin text and sometimes return these look-alikes ("Хо2" for "Xo2"), so they
# don't count as evidence of the script.
_LOOKALIKES = set("АВЕЅІЈКМНОРСТХУаеіјорсхуѕԁԛԝ" "ΑΒΕΖΗΙΚΜΝΟΡΤΥΧαικνορτυχ")
# Also letters that look like Latin small capitals in OCR output (в н т м к ь п и л).
_LOOKALIKES_WIDE = _LOOKALIKES | set("вкмнтьпилгБГПИЛ")


def script_counts(text: str) -> Counter:
    return Counter(s for s in (char_script(ch) for ch in text if ch not in _LOOKALIKES) if s)


SCRIPT_MIN_CONF = 0.7  # OCR confidence for a reading to count as writing-system evidence
_DENSE = {"Hani", "Hang", "Kana"}  # one character carries a syllable or a word


def _box_evidence(text: str) -> tuple[str, int] | None:
    """(script, letters) if one box is clear evidence of a non-Latin writing system.

    Only letters count (digits like ٥ or २ appear in many places, and OCR
    readers produce them from noise), look-alikes of Latin letters don't
    count, and the box needs enough *different* letters (3, or 2 for Han,
    Hangul and kana): repeated junk like 川川 or ШШШ is noise.
    """
    letters = [ch for ch in text if unicodedata.category(ch).startswith("L")]
    by_script: dict[str, list[str]] = {}
    for ch in letters:
        sc = char_script(ch)
        if sc and sc != "Latn":
            by_script.setdefault(sc, []).append(ch)
    if not by_script:
        return None
    if "Kana" in by_script and "Hani" in by_script:  # Japanese mixes the two
        by_script["Kana"] += by_script.pop("Hani")
    sc, chars = max(by_script.items(), key=lambda kv: len(kv[1]))
    need = 2 if sc in _DENSE else 3
    if len(set(chars)) < need:
        return None
    # At least one letter that can't pass for Latin ("нот" is probably HOT; "Москва" is
    # unreadable either way for OCR, so it is missed, which is the safe direction).
    if not any(ch not in _LOOKALIKES_WIDE for ch in chars):
        return None
    return sc, len(chars)


def dominant_script(items, min_conf: float = SCRIPT_MIN_CONF, share: float = 2 / 3) -> str | None:
    """The non-Latin writing system that the confident text boxes clearly agree on, or None.

    items: texts, or (text, confidence) pairs. A script wins only if it holds
    at least `share` of the letters in evidence boxes, so a photo where
    readers produced a jumble of scripts gives no clue. Any kana makes the
    answer Kana (Japanese mixes kana with Han characters).
    """
    c = Counter()
    for it in items:
        text, conf = (it, 1.0) if isinstance(it, str) else it
        if conf < min_conf:
            continue
        ev = _box_evidence(text)
        if ev:
            c[ev[0]] += ev[1]
    if not c:
        return None
    if "Kana" in c:
        c["Kana"] += c.pop("Hani", 0)
    code, n = c.most_common(1)[0]
    return code if n >= share * sum(c.values()) else None


# ---------- CLDR tables ----------

@lru_cache(maxsize=1)
def _cldr():
    """(territory -> {language: share 0..1}, language -> CLDR script code)."""
    from babel.core import get_global
    from babel.languages import get_territory_language_info

    likely = get_global("likely_subtags")
    terr = {}
    for t in get_global("territory_languages"):
        if not (len(t) == 2 and t.isalpha()):
            continue
        info = get_territory_language_info(t)
        terr[t] = {lang: min(1.0, d.get("population_percent", 0) / 100) for lang, d in info.items()}

    def script_of(lang: str) -> str | None:
        if "_" in lang:  # e.g. "sr_Latn", "uz_Arab"
            parts = lang.split("_")
            if len(parts[1]) == 4:
                return parts[1]
        full = likely.get(lang.split("_")[0])
        if full:
            for part in full.split("_")[1:]:
                if len(part) == 4:
                    return part
        return None

    lang_script = {lang: script_of(lang) for langs in terr.values() for lang in langs}
    return terr, lang_script


def script_likelihood(script: str, floor: float = 0.001) -> dict[str, float]:
    """P(seeing this script | country): the share of people whose language writes it."""
    terr, lang_script = _cldr()
    wanted = _SCRIPT_TO_CLDR.get(script, {script})
    out = {}
    for t, langs in terr.items():
        share = sum(p for lang, p in langs.items() if lang_script.get(lang) in wanted)
        out[t] = max(floor, min(1.0, share))
    return out


def language_likelihood(lang_iso639_1: str, floor: float = 0.001) -> dict[str, float]:
    """P(seeing this language | country): its share of speakers there (CLDR)."""
    terr, _ = _cldr()
    out = {}
    for t, langs in terr.items():
        share = sum(p for lang, p in langs.items() if lang.split("_")[0] == lang_iso639_1)
        out[t] = max(floor, min(1.0, share))
    return out


# ---------- web endings and phone prefixes ----------

def web_phone_countries(texts: list[str]) -> list[str]:
    """Country codes named by web endings or +NN phone prefixes (one entry per mention)."""
    found = []
    for t in texts:
        low = t.lower().replace(" .", ".").replace(". ", ".")
        for m in _DOMAIN.finditer(low):
            tld = m.group(1)
            if tld in VANITY_TLDS:
                continue
            found.append(_TLD_TO_ISO.get(tld, tld.upper()))
        for m in _PHONE.finditer(t):
            found.extend(_phone_regions(m.group(1)))
    import pycountry
    return [c for c in found if pycountry.countries.get(alpha_2=c) is not None]


def _phone_regions(digits: str) -> list[str]:
    """Regions for the longest valid country calling code at the start of digits."""
    import phonenumbers

    for n in (3, 2, 1):
        if len(digits) >= n:
            regions = phonenumbers.region_codes_for_country_code(int(digits[:n]))
            regions = [r for r in regions if r != "001"]
            if regions:
                # +1 and +7 cover several countries; keep the main one first and let the map spread.
                return regions[:1] if len(regions) > 3 else regions
    return []


def counts_to_likelihood(codes: list[str], floor: float = 0.001) -> dict[str, float]:
    """Countries named n times get likelihood ~ 1 (scaled by share of mentions); the rest a floor."""
    c = Counter(codes)
    total = sum(c.values())
    terr, _ = _cldr()
    return {t: max(floor, c.get(t, 0) / total) for t in set(terr) | set(c)}


# ---------- place names ----------

@lru_cache(maxsize=1)
def _places():
    """name -> list of (lat, lon, population), from GeoNames cities15000."""
    import pandas as pd

    cols = ["geonameid", "name", "asciiname", "alternatenames", "lat", "lon", "fclass", "fcode", "cc", "cc2",
            "a1", "a2", "a3", "a4", "population", "elevation", "dem", "tz", "mod"]
    df = pd.read_csv(GEONAMES, sep="\t", header=None, names=cols, usecols=["name", "asciiname", "alternatenames",
                                                                         "lat", "lon", "population"],
                     dtype={"alternatenames": str}, keep_default_na=False, quoting=3)
    index: dict[str, list[tuple[float, float, float]]] = {}
    for name, ascii_name, alts, lat, lon, pop in df.itertuples(index=False):
        names = {name, ascii_name}
        # Other-script names (e.g. 東京, Москва) are long enough to be safe.
        names |= {a for a in alts.split(",") if len(a) >= 2 and any(char_script(ch) not in (None, "Latn") for ch in a)}
        for n in names:
            if n:
                index.setdefault(n, []).append((float(lat), float(lon), float(pop)))
    return index


_WORD = re.compile(r"[^\W\d_]+(?:[ '-][^\W\d_]+)?", re.UNICODE)


def _common_word(token: str) -> bool:
    """True for everyday words in major languages ("Nice", "Split", "Mobile", "Bath")."""
    from wordfreq import zipf_frequency

    low = token.lower()
    return any(zipf_frequency(low, lang) >= 3.5 for lang in ("en", "fr", "de", "es", "it", "pt", "nl"))


def place_matches(texts: list[str], min_len: int = 4, min_pop_if_common: float = 1_000_000):
    """Towns named in the text: list of (name, [(lat, lon, population), ...])."""
    index = _places()
    out = []
    seen = set()
    for t in texts:
        for m in _WORD.finditer(t):
            tok = m.group(0)
            candidates = [tok] + ([tok.split()[0]] if " " in tok else [])
            for c in candidates:
                if c in seen or c not in index:
                    continue
                latin = all(char_script(ch) in ("Latn", None) for ch in c)
                if latin:
                    if len(c) < min_len or not c[0].isupper() or c.isupper() and len(c) <= 4:
                        continue
                    places = index[c]
                    if _common_word(c):
                        places = [p for p in places if p[2] >= min_pop_if_common]
                    if not places:
                        continue
                else:
                    places = index[c]
                seen.add(c)
                out.append((c, places))
    return out


# ---------- all clues for one photo ----------

def clues_for_photo(boxes: list[dict], detect_language=None) -> dict:
    """All clues from one photo's OCR boxes ({"text", "conf"}). Missing clue -> None.

    detect_language: optional callable(text) -> (iso639_1, confidence) or None.
    """
    texts = [b["text"] for b in boxes if b.get("conf", 0) >= MIN_CONF and b.get("text", "").strip()
             and not any(w in b["text"].lower() for w in CAPTURE_WATERMARKS)]
    out = {"script": None, "language": None, "web_phone": None, "place": None, "n_text": len(texts)}
    if not texts:
        return out
    s = dominant_script([(b["text"], b.get("conf", 0)) for b in boxes
                         if not any(w in b.get("text", "").lower() for w in CAPTURE_WATERMARKS)])
    if s:
        out["script"] = {"code": s, "lik": script_likelihood(s)}
    if detect_language is not None:
        latin = " ".join(t for t in texts if script_counts(t).get("Latn", 0) >= 3)
        if sum(ch.isalpha() for ch in latin) >= 20:
            got = detect_language(latin)
            if got:
                lang, conf = got
                # English is common on signs everywhere, but CLDR's English shares already say so
                # (e.g. ~56% in Germany), so it is a weak clue rather than none; tuning decides its weight.
                out["language"] = {"code": lang, "conf": conf, "lik": language_likelihood(lang)}
    wp = web_phone_countries(texts)
    if wp:
        out["web_phone"] = {"codes": sorted(set(wp)), "lik": counts_to_likelihood(wp)}
    places = place_matches(texts)
    if places:
        pts = [(lat, lon, pop) for _, ps in places for lat, lon, pop in ps]
        out["place"] = {"names": [n for n, _ in places], "points": pts}
    return out
