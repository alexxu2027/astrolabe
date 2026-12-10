"""PLONK (Dufour et al., CVPR 2025; MIT), the OSV-5M street-view checkpoint.

PLONK is a generative model. Given an image, it draws many candidate places
from its learned distribution. We draw `n_samples` per image and weight each
by how crowded its neighbourhood is (a kernel density estimate on the sphere).
The point guess is the densest sample, which is an estimate of the mode.

The checkpoint conditions on StreetCLIP's vision CLS token, so it shares the
StreetCLIP encoder (and its cache) instead of loading a second copy.
"""

from __future__ import annotations

from typing import Sequence
from unittest import mock

import numpy as np
import torch
from PIL import Image

from ..compat import allow_torchvision_import
from ..encoders import StreetCLIPEncoder
from .base import PriorOutput

CHECKPOINT = "nicolas-dufour/PLONK_OSV_5M"


def _density_weights(lats: np.ndarray, lons: np.ndarray, bandwidth_km: float) -> np.ndarray:
    lat, lon = np.radians(lats), np.radians(lons)
    xyz = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], axis=-1)
    cos_d = np.clip(xyz @ xyz.T, -1.0, 1.0)
    d_km = 6371.0 * np.arccos(cos_d)
    dens = np.exp(-0.5 * (d_km / bandwidth_km) ** 2).sum(axis=1)
    return dens / dens.sum()


class PlonkPrior:
    name = "plonk"
    batch_size = 16

    def __init__(self, n_samples: int = 64, bandwidth_km: float = 100.0, cfg: float = 0.0,
                 num_steps: int = 32, seed: int = 0):
        allow_torchvision_import()
        import plonk.pipe as pp

        self.encoder = StreetCLIPEncoder.shared()
        # The pipeline would load its own StreetCLIP copy; we supply embeddings instead.
        with mock.patch.object(pp, "load_prepocessing", lambda **_: None):
            self.pipe = pp.PlonkPipeline(CHECKPOINT, device=self.encoder.device)
        self.n_samples = n_samples
        self.bandwidth_km = bandwidth_km
        self.cfg = cfg
        self.num_steps = num_steps  # PLONK's own demo uses 32 (library default 250)
        self.generator = torch.Generator(device=self.encoder.device).manual_seed(seed)

    @torch.no_grad()
    def predict(self, images: Sequence[Image.Image], keys: Sequence[str] | None = None) -> list[PriorOutput]:
        cls_tokens, _ = self.encoder.encode(images, keys)
        emb = torch.from_numpy(cls_tokens).to(self.encoder.device)
        n, s = emb.shape[0], self.n_samples
        batch = {
            "emb": emb.repeat_interleave(s, dim=0),
            "y": torch.randn(n * s, 3, device=self.encoder.device, generator=self.generator),
        }
        out = self.pipe.sampler(self.pipe.model, batch, conditioning_keys="emb",
                                scheduler=self.pipe.scheduler, num_steps=self.num_steps, cfg_rate=self.cfg, generator=self.generator)
        deg = np.degrees(self.pipe.postprocessing(out).cpu().numpy()).reshape(n, s, 2)
        outs = []
        for pts in deg:
            w = _density_weights(pts[:, 0], pts[:, 1], self.bandwidth_km)
            order = np.argsort(-w)
            outs.append(PriorOutput(lats=pts[order, 0], lons=pts[order, 1], weights=w[order]))
        return outs
