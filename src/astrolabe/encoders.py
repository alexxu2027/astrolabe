"""Shared image encoders, with an on-disk cache so two priors can reuse one pass.

StreetCLIP (geolocal/StreetCLIP, CC BY-NC 4.0) is a CLIP ViT-L/14 at 336 px,
fine-tuned on street views. Two priors use it:
  - the StreetCLIP prior compares the projected image embedding to text prompts;
  - PLONK's OSV-5M checkpoint conditions on the vision CLS token (pre-projection).
One forward pass yields both, so each image is encoded once.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .pins import MODELS

STREETCLIP_ID = "geolocal/StreetCLIP"


class StreetCLIPEncoder:
    _shared: StreetCLIPEncoder | None = None

    @classmethod
    def shared(cls, device: str | None = None) -> StreetCLIPEncoder:
        if cls._shared is None:
            cls._shared = cls(device)
        return cls._shared

    def __init__(self, device: str | None = None):
        from transformers import CLIPModel, CLIPProcessor

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = CLIPModel.from_pretrained(STREETCLIP_ID, revision=MODELS[STREETCLIP_ID]).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(STREETCLIP_ID, revision=MODELS[STREETCLIP_ID])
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


DINOV2_ID = "facebook/dinov2-with-registers-large"  # Apache-2.0
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def dinov2_preprocess(im: Image.Image, size: int = 336) -> np.ndarray:
    """PLONK's DINOv2 preprocessing, done with PIL instead of torchvision.

    Largest centred square crop (torchvision's rounding), bicubic resize to
    336, scale to [0, 1], ImageNet mean/std. Returns (3, size, size) float32.
    """
    im = im.convert("RGB")
    w, h = im.size
    s = min(w, h)
    left, top = int(round((w - s) / 2.0)), int(round((h - s) / 2.0))
    im = im.crop((left, top, left + s, top + s)).resize((size, size), Image.BICUBIC)
    x = (np.asarray(im, dtype=np.float32) / 255.0 - _IMAGENET_MEAN) / _IMAGENET_STD
    return x.transpose(2, 0, 1)


class DinoV2Encoder:
    """DINOv2 ViT-L/14 with registers: the image encoder PLONK's YFCC checkpoint was trained on.

    PLONK's own pipeline loads it with torch.hub, which downloads and runs code
    from GitHub at the branch head and needs torchvision (none on Windows ARM).
    The same weights load from Hugging Face through transformers instead; the
    output used is the layer-normed CLS token, as torch.hub's forward returns.
    scripts/check_dinov2.py compares the two on real images.
    """

    _shared: DinoV2Encoder | None = None

    @classmethod
    def shared(cls, device: str | None = None) -> DinoV2Encoder:
        if cls._shared is None:
            cls._shared = cls(device)
        return cls._shared

    def __init__(self, device: str | None = None):
        from transformers import AutoModel

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = AutoModel.from_pretrained(DINOV2_ID, revision=MODELS[DINOV2_ID]).to(self.device).eval()
        self.cache: dict[str, np.ndarray] = {}

    @torch.no_grad()
    def _run(self, images: Sequence[Image.Image]) -> np.ndarray:
        x = torch.from_numpy(np.stack([dinov2_preprocess(im) for im in images])).to(self.device)
        return self.model(pixel_values=x).pooler_output.cpu().numpy()

    def encode(self, images: Sequence[Image.Image], keys: Sequence[str] | None = None) -> np.ndarray:
        if keys is None:
            return self._run(images)
        missing = [i for i, k in enumerate(keys) if k not in self.cache]
        if missing:
            out = self._run([images[i] for i in missing])
            for j, i in enumerate(missing):
                self.cache[keys[i]] = out[j]
        return np.stack([self.cache[k] for k in keys])

    def save_cache(self, path: Path) -> None:
        keys = list(self.cache)
        np.savez_compressed(path, keys=np.array(keys, dtype=str), cls=np.stack([self.cache[k] for k in keys]))

    def load_cache(self, path: Path) -> int:
        d = np.load(path)
        for k, c in zip(d["keys"], d["cls"]):
            self.cache[str(k)] = c
        return len(d["keys"])
