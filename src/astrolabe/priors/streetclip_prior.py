"""StreetCLIP zero-shot over countries (Haas et al. 2023; weights CC BY-NC 4.0).

Each country becomes a text prompt; the image is scored against all of them.
The output is one candidate per country, placed at that country's centre, with
the softmax probability as its weight. This makes it a country classifier
first: its distance scores are coarse by design (a right-country guess still
lands at the centre), so read its country accuracy, not its 1 km / 25 km rows.

Non-commercial license: allowed for this portfolio project, and kept
removable. Nothing else depends on this module.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from PIL import Image

from ..countries import CountryLookup
from ..encoders import StreetCLIPEncoder
from .base import PriorOutput

PROMPT = "A Street View photo in {}."


class StreetCLIPPrior:
    name = "streetclip"
    batch_size = 16

    def __init__(self, countries: CountryLookup, temperature: float = 100.0):
        self.encoder = StreetCLIPEncoder.shared()
        c = countries.centres()
        self.codes = c["country"].to_numpy()
        self.lats, self.lons = c["lat"].to_numpy(), c["lon"].to_numpy()
        text = self.encoder.encode_text([PROMPT.format(n) for n in c["name"]])
        self.text = text / np.linalg.norm(text, axis=1, keepdims=True)
        self.temperature = temperature  # CLIP's usual logit scale

    def country_probs(self, embeds: np.ndarray) -> np.ndarray:
        """(n_images, n_countries) softmax probabilities, columns in the order of self.codes."""
        emb = embeds / np.linalg.norm(embeds, axis=1, keepdims=True)
        logits = self.temperature * emb @ self.text.T
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        return probs / probs.sum(axis=1, keepdims=True)

    def predict(self, images: Sequence[Image.Image], keys: Sequence[str] | None = None) -> list[PriorOutput]:
        _, emb = self.encoder.encode(images, keys)
        probs = self.country_probs(emb)
        outs = []
        for p in probs:
            order = np.argsort(-p)
            outs.append(PriorOutput(lats=self.lats[order], lons=self.lons[order], weights=p[order]))
        return outs
