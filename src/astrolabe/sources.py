"""The fusion sources, and how one photo's map is built for each of them.

Shared by scripts/fuse.py (which scores the system) and scripts/make_site.py
(which shows it), so the page always uses exactly the maps that were scored.

Sources, in the order fusion weights use (results/fusion_model.json):
  plonk, plonk_yfcc, osv5m_baseline, geoclip   maps from candidate points
  streetclip                                   StreetCLIP's zero-shot country guesses
  script, language, web_phone, place           text clues from OCR (None when they don't fire)
  drive_side                                   our own model, in use since it passed docs/clue_rule.md
  everyday                                     our own model for everyday photos, in use since it passed the same rule
  poles                                        our own model, not in use: it did not pass
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .datasets import OCR
from .fusion import country_map, likelihood_map
from .hexmap import Base, HexMap, from_points

ROOT = Path(__file__).resolve().parents[2]

MAP_SOURCES = ["plonk", "plonk_yfcc", "osv5m_baseline", "geoclip"]
IMAGE_SOURCES = MAP_SOURCES + ["streetclip"]
# A text clue that doesn't fire on a photo is a flat map there (no effect).
TEXT_SOURCES = ["script", "language", "web_phone", "place"]
TRAINED_SOURCES = ["drive_side", "everyday"]  # clues from models we trained, in use
SOURCES = IMAGE_SOURCES + TEXT_SOURCES + TRAINED_SOURCES
LABELS = {"plonk": "PLONK (road)", "plonk_yfcc": "PLONK (Flickr)", "osv5m_baseline": "OSV-5M baseline",
          "geoclip": "GeoCLIP", "streetclip": "StreetCLIP countries", "script": "Text: writing system",
          "language": "Text: language", "web_phone": "Text: web endings and phone codes",
          "place": "Text: place names", "drive_side": "Driving side (our model)",
          "poles": "Utility poles (our model)", "everyday": "Everyday photos (our model)",
          "all text clues": "all text clues"}

PLACE_BANDWIDTH_KM = 50
LANG_MIN_CONF = 0.6
# Prompts for the zero-shot road-photo switch (averaged per side).
ROAD_PROMPTS = ["a photo taken from a car on a road", "a Street View photo", "a dashcam photo of a road"]
EVERYDAY_PROMPTS = ["a holiday photo someone took", "a photo of a famous landmark", "a photo of people",
                    "a photo taken indoors", "a photo of nature"]
CLUE_MASS = 0.999  # StreetCLIP's clue keeps its most likely countries up to this much probability
CLUE_MAX = 40


def use_trained(names: list[str]) -> None:
    """Set which of our trained clues are in use, in this process. The lists change in place."""
    unknown = set(names) - set(TRAINED_LOADERS)
    if unknown:
        raise ValueError(f"unknown clues: {sorted(unknown)}")
    TRAINED_SOURCES[:] = names
    SOURCES[:] = IMAGE_SOURCES + TEXT_SOURCES + TRAINED_SOURCES


def side_clue(logit: float, temperature: float, codes) -> dict:
    """The driving-side model's answer for one photo, as a likelihood for every country.

    The model is trained with both sides equally likely, so p and 1 - p are
    in proportion to how well each side explains the photo. Antarctica has no
    traffic and gets the middle value.
    """
    from .calibrate import sigmoid
    from .driving import drives_left

    p = float(np.clip(sigmoid(logit / temperature), 1e-4, 1 - 1e-4))
    return {"p_left": p, "lik": {c: 0.5 if c == "AQ" else p if drives_left(c) else 1 - p for c in codes}}


def load_side_clues(ds_name: str, ids: list[str], codes) -> list[dict | None]:
    """Driving-side clues in the order of ids, from scripts/predict_drive_side.py. A missing photo is an error."""
    import pandas as pd

    from .datasets import BLURRED

    t = json.loads((ROOT / "results" / "drive_side_folds.json").read_text(encoding="utf-8"))["temperature"]
    s = pd.read_csv(BLURRED / "drive_side" / f"{ds_name}.csv", dtype={"id": str}).set_index("id")["logit"]
    return [side_clue(float(s.loc[i]), t, codes) for i in ids]


def pole_clue(ratios: dict[str, float], codes) -> dict:
    """The pole models' answer for one photo, as a likelihood for every country.

    `ratios` holds how much better each country explains the poles than an average one does, as a log. A country the
    models can't name gets the average, 1: left out, it would count as the least likely of all (fusion.likelihood_map).
    """
    return {"best": max(ratios, key=ratios.get), "lik": {c: float(np.exp(ratios.get(c, 0.0))) for c in codes}}


def load_pole_clues(ds_name: str, ids: list[str], codes) -> list[dict | None]:
    """Pole clues in the order of ids, from scripts/predict_poles.py; None for a photo without a usable pole."""
    import pandas as pd

    from .datasets import BLURRED

    t = pd.read_parquet(BLURRED / "poles" / f"{ds_name}.parquet").set_index("id")
    missing = set(ids) - set(t.index)
    if missing:
        raise KeyError(f"{ds_name}: {len(missing)} photos were never searched for poles")
    names = [c for c in t.columns if c != "poles"]
    return [pole_clue(dict(zip(names, t.loc[i, names].astype(float))), codes) if t.at[i, "poles"] else None for i in ids]


def load_everyday_maps(ds_name: str, ids: list[str], codes) -> list[dict | None]:
    """Our everyday-photo model's maps in the order of ids, from scripts/predict_everyday.py. A missing photo is an error."""
    from .datasets import BLURRED

    with np.load(BLURRED / "everyday" / f"{ds_name}.npz", allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    at = {p: i for i, p in enumerate(d["ids"].tolist())}
    cut = lambda i: slice(d["start"][i], d["start"][i + 1])
    return [{"cells": d["cells"][cut(at[p])].copy(), "probs": d["probs"][cut(at[p])].copy(), "background": float(d["background"][at[p]])}
            for p in ids]


TRAINED_LOADERS = {"drive_side": load_side_clues, "poles": load_pole_clues, "everyday": load_everyday_maps}
# Kept out of the road recipe: on road photos it only helped for photographers it trained on (docs/plan_everyday.md).
EVERYDAY_ONLY = {"everyday"}


def add_trained_clues(texts: list[dict | None], ds_name: str, ids: list[str], codes) -> list[dict | None]:
    """The photos' text clues with the trained clues in use added to them."""
    for name in TRAINED_SOURCES:
        texts = [{**(t or {}), name: c} for t, c in zip(texts, TRAINED_LOADERS[name](ds_name, ids, codes), strict=True)]
    return texts


def streetclip_clue(probs: np.ndarray, codes) -> dict[str, float]:
    """StreetCLIP's country probabilities for one photo, keeping the top countries up to CLUE_MASS."""
    order = np.argsort(-probs)
    keep = order[: min(CLUE_MAX, int(np.searchsorted(np.cumsum(probs[order]), CLUE_MASS)) + 1)]
    return {str(codes[j]): float(probs[j]) for j in keep}


def text_map(name: str, payload, background: float, base: Base, country_cells) -> HexMap | None:
    """A text or trained clue's map, or None when it didn't fire."""
    if payload is None:
        return None
    if name == "everyday":  # already a map, with the background it was tuned with
        return HexMap(res=base.res, cells=payload["cells"], probs=payload["probs"], background=payload["background"], base=base)
    if name == "place":
        lats, lons, pops = np.array(payload["points"]).T
        return from_points(lats, lons, np.maximum(pops, 1.0), res=base.res, bandwidth_km=PLACE_BANDWIDTH_KM,
                           background=background, base=base)
    return likelihood_map(payload["lik"], country_cells, background=background, base=base)


def source_maps(cands: dict, clue: dict, text: dict | None, settings: dict, base: Base,
                country_cells) -> list[HexMap | None]:
    """Every source's map for one photo, in SOURCES order.

    cands: name -> (lats, lons, weights) for each of MAP_SOURCES; clue: StreetCLIP's
    country probabilities; text: the photo's text clues (textclues.clues_for_photo) or None.
    """
    maps: list[HexMap | None] = []
    for name in MAP_SOURCES:
        lats, lons, w = cands[name]
        s = settings[name]
        maps.append(from_points(lats, lons, w, res=base.res, bandwidth_km=s["bandwidth_km"],
                                background=s["background"], base=base))
    maps.append(country_map(clue, country_cells, background=settings["streetclip"]["background"], base=base))
    for name in TEXT_SOURCES + TRAINED_SOURCES:
        maps.append(text_map(name, (text or {}).get(name), settings.get(name, {}).get("background", 0.1), base,
                             country_cells))
    return maps


def language_detector():
    """A callable(text) -> (iso639_1, confidence) or None, for textclues.clues_for_photo."""
    from lingua import LanguageDetectorBuilder

    det = LanguageDetectorBuilder.from_all_languages().with_preloaded_language_models().build()

    def detect(text):
        vals = det.compute_language_confidence_values(text)
        if not vals or vals[0].value < LANG_MIN_CONF:
            return None
        return vals[0].language.iso_code_639_1.name.lower(), float(vals[0].value)

    return detect


def load_text_clues(ds_name: str, ids: list[str], borders) -> list[dict | None]:
    """Text clues per photo (same order as ids) from data/blurred/ocr/<set>.jsonl, or all None if it is missing."""
    f = OCR / f"{ds_name}.jsonl"
    if not f.exists():
        print(f"{ds_name}: no OCR file ({f.relative_to(ROOT)}); text clues off")
        return [None] * len(ids)
    from .textclues import clues_for_photo

    detect = language_detector()
    boxes = {}
    for line in f.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            boxes[r["id"]] = r["boxes"]
    missing = sum(i not in boxes for i in ids)
    if missing:
        print(f"{ds_name}: {missing} photos have no OCR yet; their text clues are off")
    out = []
    for i in ids:
        c = clues_for_photo(boxes.get(i, []), detect_language=detect)
        if c.get("place"):
            # country of the most populous matched town, for reports
            lat, lon, _ = max(c["place"]["points"], key=lambda p: p[2])
            c["place"]["top_country"] = str(borders.country_of(lat, lon)[0])
        out.append(c)
    return out


def describe_text(x) -> str:
    """A short description of the text clues that fired."""
    if not x:
        return ""
    parts = []
    if x.get("script"):
        parts.append(f"writing system {x['script']['code']}")
    if x.get("language"):
        parts.append(f"language {x['language']['code']}")
    if x.get("web_phone"):
        parts.append("web/phone " + ", ".join(x["web_phone"]["codes"]))
    if x.get("place"):
        parts.append("place names " + ", ".join(x["place"]["names"]))
    return "; ".join(parts)
