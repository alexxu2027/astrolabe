"""The answer for one new photo: the same models, weights and certainty as the published results.

    live = Live()                   # loads every model; about a minute
    a = live.answer(photo)          # a dict the demo page can draw; nothing is stored

A clearly everyday photo is read as three squares, not only its middle one, as in the published results; that takes
about three times as long. Two differences from the published scores, both in docs/plan_demo.md: the driving side is
the average of the five models, and text clues are off.
"""

from __future__ import annotations

import json
import time

import h3
import numpy as np
from PIL import Image

from .calibrate import corrected
from .countries import CountryLookup, country_name
from .datasets import ROOT, get
from .faces import blur_faces
from .fusion import CountryTable, FusionModel, fuse, stack, zero_shot_feature
from .hexmap import Base, cell_area_km2
from .sources import EVERYDAY_PROMPTS, MAP_SOURCES, ROAD_PROMPTS, SOURCES, source_maps, streetclip_clue
from .trainset import BIG
from .views import average, views
from .why import explain_photo

MOST = 300  # hexagons sent to the page
SHARE = 0.95  # of the map's probability that they hold, if that many are enough
DRAWS = 256  # as published


class Live:
    def __init__(self, device: str = "cpu"):
        import pandas as pd

        from .borders import Borders
        from .driveside import LiveDriveSide
        from .encoders import DinoV2Encoder, StreetCLIPEncoder
        from .everyday import LiveEveryday
        from .priors.geoclip_prior import GeoCLIPPrior
        from .priors.osv5m_baseline_prior import OSV5MBaselinePrior
        from .priors.plonk_prior import PlonkPrior
        from .priors.streetclip_prior import StreetCLIPPrior

        results = ROOT / "results"
        self.model = FusionModel.load(results / "fusion_model.json")
        if self.model.sources != SOURCES:
            raise RuntimeError("results/fusion_model.json was made with other sources; run scripts/fuse.py")
        self.curve = json.loads((results / "confidence.json").read_text(encoding="utf-8"))["model"]
        res = self.model.raw["res"]
        self.cells = Borders().cells(res)
        self.base = Base(res, frozenset().union(*self.cells.values()), sea_share=self.model.raw["sea_share"])
        self.table, self.codes = CountryTable(self.cells), list(self.cells)

        enc = StreetCLIPEncoder.shared(device)  # first, so that everything built on it uses the same device
        DinoV2Encoder.shared(device)
        ids = pd.read_csv(get("osv5m").sample, dtype={"id": str}, usecols=["id"])["id"]
        self.countries = StreetCLIPPrior(CountryLookup(ROOT / "data" / "osv5m" / "test.csv", exclude_ids=ids))
        self.road_text, self.everyday_text = enc.encode_text(ROAD_PROMPTS), enc.encode_text(EVERYDAY_PROMPTS)
        self.priors = {"plonk": PlonkPrior("osv5m", n_samples=DRAWS), "plonk_yfcc": PlonkPrior("yfcc", n_samples=DRAWS),
                       "osv5m_baseline": OSV5MBaselinePrior(top_k=200, device=device), "geoclip": GeoCLIPPrior(top_k=1000, device=device)}
        self.side = LiveDriveSide(BIG / "runs", results / "drive_side_live.json", device)
        self.everyday = LiveEveryday(self.base, self.cells, device)

    def answer(self, photo: Image.Image) -> dict:
        t = time.time()
        photo, faces = blur_faces(photo)
        enc, ims, keys = self.countries.encoder, [photo], ["now"]
        try:
            emb = enc.encode(ims, keys)[1]  # kept for the moment: PLONK's road model uses the same pass
            road = float(self.model.road_likeness(zero_shot_feature(emb, self.road_text, self.everyday_text))[0])
            if whole := self.model.reads_whole(road):
                ims, keys = views(photo), ["middle", "one end", "other end"]
                emb = enc.encode(ims, keys)[1]
            clue = streetclip_clue(self.countries.country_probs(emb).mean(0), self.countries.codes)
            cands = {}
            for name in MAP_SOURCES:
                p = self.priors[name]
                if name.startswith("plonk"):
                    p.generator.manual_seed(0)  # the same photo always gets the same answer
                    got = p.predict(ims, keys if name == "plonk" else None)
                    got = [(o.lats, o.lons, np.full(len(o.lats), 1 / len(o.lats))) for o in got]
                else:
                    got = [(o.lats, o.lons, o.weights) for o in p.predict(ims)]
                cands[name] = average(got) if whole else got[0]
        finally:
            enc.cache.clear()  # nothing of the photo stays behind
        clues = {"drive_side": self.side([photo], self.codes)[0], "everyday": self.everyday(photo)}
        st = stack(source_maps(cands, clue, clues, self.model.settings, self.base, self.cells))
        w = self.model.weights_for(road)
        m, why = fuse(st, w), explain_photo(st, w, self.table, road, self.model.sources, clues, self.curve)
        q, total = self.table.probs(m), m.totals
        n = min(MOST, len(total), int(np.searchsorted(np.cumsum(total), SHARE)) + 1)
        top = np.argsort(-q)[:5]
        sure = float(corrected(np.array([q[top[0]]]), np.array([road]), self.curve)[0])
        return {
            "photo": photo, "faces": len(faces), "country": country_name(str(self.table.codes[top[0]])), "sure": round(sure, 3),
            "word": why["word"], "line": why["line"], "road_like": round(road, 2), "whole": whole,
            "top": [[country_name(str(self.table.codes[i])), round(float(q[i]), 4)] for i in top],
            "rings": [np.round(np.array(h3.cell_to_boundary(str(c)))[:, ::-1], 2).ravel().tolist() for c in m.cells[:n]],
            "p": [float(f"{x:.3g}") for x in total[:n]], "centre": [round(float(v)) for v in m.top],
            "across_km": round((cell_area_km2(m.res) * 4 / np.pi) ** 0.5 / 5) * 5, "seconds": round(time.time() - t, 1),
        }
