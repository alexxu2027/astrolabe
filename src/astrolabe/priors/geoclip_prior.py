"""GeoCLIP (Vivanco et al., NeurIPS 2023; MIT) as an image prior.

GeoCLIP scores an image against a fixed gallery of 100,000 GPS points. The
gallery side never changes, so its features are computed once and cached; each
image then costs one CLIP ViT-L/14 pass plus a matrix multiply.

torchvision is not installed on Windows ARM (no wheel). GeoCLIP only needs it in
geoclip/train/dataloader.py, which its package never imports, so nothing breaks.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from ..pins import folder
from .base import PriorOutput


class GeoCLIPPrior:
    name = "geoclip"

    def __init__(self, top_k: int = 100, device: str | None = None, batch_size: int = 16):
        from geoclip import GeoCLIP

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.top_k = top_k
        self.batch_size = batch_size
        self.model = GeoCLIP(clip_path=folder("openai/clip-vit-large-patch14")).to(self.device).eval()

        with torch.no_grad():
            gallery = self.model.gps_gallery.to(self.device)
            self.gallery_deg = gallery.cpu().numpy()  # (N, 2) lat, lon degrees
            feats = self.model.location_encoder(gallery)
            self.gallery_feats = F.normalize(feats, dim=1)
            self.logit_scale = self.model.logit_scale.exp()

    @torch.no_grad()
    def predict(self, images: Sequence[Image.Image]) -> list[PriorOutput]:
        outs: list[PriorOutput] = []
        enc = self.model.image_encoder
        for start in range(0, len(images), self.batch_size):
            batch = [im.convert("RGB") for im in images[start : start + self.batch_size]]
            pixels = enc.preprocess_image(batch).to(self.device)
            img_feats = F.normalize(enc(pixels), dim=1)
            probs = (self.logit_scale * img_feats @ self.gallery_feats.t()).softmax(dim=-1)
            top = torch.topk(probs, self.top_k, dim=1)
            for vals, idx in zip(top.values.cpu().numpy(), top.indices.cpu().numpy()):
                pts = self.gallery_deg[idx]
                outs.append(PriorOutput(lats=pts[:, 0], lons=pts[:, 1], weights=vals.astype(np.float64)))
        return outs
