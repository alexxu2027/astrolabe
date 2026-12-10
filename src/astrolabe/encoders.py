"""Shared image encoders, with an on-disk cache so two priors can reuse one pass.

StreetCLIP (geolocal/StreetCLIP, CC BY-NC 4.0) is a CLIP ViT-L/14 at 336 px,
fine-tuned on street views. Two priors use it:
  - the StreetCLIP prior compares the projected image embedding to text prompts;
  - PLONK's OSV-5M checkpoint conditions on the vision CLS token (pre-projection).
One forward pass yields both, so each image is encoded once.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image

STREETCLIP_ID = "geolocal/StreetCLIP"


class StreetCLIPEncoder:
    _shared: "StreetCLIPEncoder | None" = None

    @classmethod
    def shared(cls, device: str | None = None) -> "StreetCLIPEncoder":
        if cls._shared is None:
            cls._shared = cls(device)
        return cls._shared

    def __init__(self, device: str | None = None):
        from transformers import CLIPModel, CLIPProcessor

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(STREETCLIP_ID).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(STREETCLIP_ID)
        self.cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    @torch.no_grad()
    def _run(self, images: Sequence[Image.Image]) -> tuple[np.ndarray, np.ndarray]:
        pixels = self.processor(images=list(images), return_tensors="pt")["pixel_values"].to(self.device)
        vis = self.model.vision_model(pixel_values=pixels)
        cls_token = vis.last_hidden_state[:, 0]  # what PLONK was trained on
        proj = self.model.visual_projection(vis.pooler_output)  # CLIP image embedding
        return cls_token.cpu().numpy(), proj.cpu().numpy()

    def encode(self, images: Sequence[Image.Image], keys: Sequence[str] | None = None):
        """Returns (cls_tokens, image_embeds) as numpy arrays, using the cache when keys are given."""
        if keys is None:
            return self._run(images)
        missing = [i for i, k in enumerate(keys) if k not in self.cache]
        if missing:
            c, p = self._run([images[i] for i in missing])
            for j, i in enumerate(missing):
                self.cache[keys[i]] = (c[j], p[j])
        cls_tokens = np.stack([self.cache[k][0] for k in keys])
        embeds = np.stack([self.cache[k][1] for k in keys])
        return cls_tokens, embeds

    @torch.no_grad()
    def encode_text(self, prompts: Sequence[str]) -> np.ndarray:
        tok = self.processor(text=list(prompts), return_tensors="pt", padding=True).to(self.device)
        out = self.model.text_model(input_ids=tok["input_ids"], attention_mask=tok["attention_mask"])
        return self.model.text_projection(out.pooler_output).cpu().numpy()

    def save_cache(self, path: Path) -> None:
        keys = list(self.cache)
        np.savez_compressed(path, keys=np.array(keys),
                            cls=np.stack([self.cache[k][0] for k in keys]),
                            proj=np.stack([self.cache[k][1] for k in keys]))

    def load_cache(self, path: Path) -> int:
        d = np.load(path)
        for k, c, p in zip(d["keys"], d["cls"], d["proj"]):
            self.cache[str(k)] = (c, p)
        return len(d["keys"])
