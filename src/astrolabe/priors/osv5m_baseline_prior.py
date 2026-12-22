"""The OSV-5M paper's best baseline (Astruc et al., CVPR 2024; code MIT).

The architecture: a CLIP ViT-L/14 (LAION DataComp) backbone and an MLP that
classifies the image into one of 11,399 quadtree cells. It also regresses an
offset inside each cell. We return the top cells, each placed at its regressed
point, weighted by the classifier's probability.

The model is built from the cloned repo's classes (scripts/fetch_osv5m_baseline.py).
We skip its torchvision preprocessing and do the same steps with PIL:
resize the short side to 224 (bicubic), center-crop to 224, then normalize
with the CLIP mean/std. The model outputs radians; we convert to degrees.
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Sequence
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from ..pins import MODELS
from .base import PriorOutput

REPO_DIR = Path(__file__).resolve().parents[3] / "data" / "vendor" / "osv5m"
HF_ID = "osv5m/baseline"
MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)


@contextmanager
def _in_repo():
    """The repo's imports and its quadtree CSV path are relative to its root."""
    old_cwd = os.getcwd()
    sys.path.insert(0, str(REPO_DIR))
    os.chdir(REPO_DIR)
    try:
        yield
    finally:
        os.chdir(old_cwd)
        sys.path.remove(str(REPO_DIR))


def preprocess(im: Image.Image) -> np.ndarray:
    im = im.convert("RGB")
    w, h = im.size
    s = 224 / min(w, h)
    im = im.resize((max(224, round(w * s)), max(224, round(h * s))), Image.BICUBIC)
    w, h = im.size
    left, top = (w - 224) // 2, (h - 224) // 2
    im = im.crop((left, top, left + 224, top + 224))
    x = (np.asarray(im, dtype=np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)


class OSV5MBaselinePrior:
    name = "osv5m_baseline"
    batch_size = 16

    def __init__(self, top_k: int = 20, device: str | None = None):
        if not REPO_DIR.exists():
            raise FileNotFoundError("Run scripts/fetch_osv5m_baseline.py first.")
        from huggingface_hub import hf_hub_download
        from hydra.utils import instantiate
        from omegaconf import OmegaConf

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.top_k = top_k
        cfg = json.loads(Path(hf_hub_download(HF_ID, "config.json", revision=MODELS[HF_ID])).read_text())
        with _in_repo():
            model = instantiate(OmegaConf.create(cfg["model"]))
        state = torch.load(hf_hub_download(HF_ID, "pytorch_model.bin", revision=MODELS[HF_ID]), map_location="cpu", weights_only=True)
        state = {k[len("model."):]: v for k, v in state.items() if k.startswith("model.")}
        # transformers 5 dropped the `vision_model.` level inside CLIPVisionModel.
        own = model.state_dict()
        state = {
            (k.replace("backbone.clip.vision_model.", "backbone.clip.")
             if k not in own and k.replace("backbone.clip.vision_model.", "backbone.clip.") in own else k): v
            for k, v in state.items()
        }
        # The checkpoint also stores the quadtree cell geometry, which the head
        # rebuilds from the repo's CSV. Check the two agree, then drop the copies.
        for k in ("cell_center", "cell_size_up", "cell_size_down"):
            saved = state.pop(f"head.{k}", None)
            if saved is not None and not torch.allclose(saved.double(), getattr(model.head, k).double(), atol=1e-6):
                raise RuntimeError(f"quadtree {k} in the checkpoint differs from the repo CSV")
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"weights don't match: missing {missing[:5]}, unexpected {unexpected[:5]}")
        self.model = model.to(self.device).eval()

    @torch.no_grad()
    def predict(self, images: Sequence[Image.Image], keys: Sequence[str] | None = None) -> list[PriorOutput]:
        x = torch.from_numpy(np.stack([preprocess(im) for im in images])).to(self.device)
        head = self.model.head
        feats = self.model.mid(self.model.backbone({"img": x}))
        logits = feats[..., : head.final_dim]
        reg = feats[..., head.final_dim :]
        if head.use_tanh:
            reg = head.scale_tanh * torch.tanh(reg)
        reg = reg.view(reg.shape[0], -1, 2)
        probs = logits.softmax(dim=-1)
        top = torch.topk(probs, self.top_k, dim=-1)

        center = head.cell_center.to(self.device).float()
        up = head.cell_size_up.to(self.device).float()
        down = head.cell_size_down.to(self.device).float()
        outs = []
        for b in range(x.shape[0]):
            cells = top.indices[b]
            r = reg[b, cells]
            size = torch.where(r > 0, up[cells], down[cells])
            norm = (center[cells] + r * size).clamp(-1, 1)  # lat/90, lon/180
            lat = (norm[:, 0] * 90.0).cpu().numpy()
            lon = (norm[:, 1] * 180.0).cpu().numpy()
            outs.append(PriorOutput(lats=lat.astype(np.float64), lons=lon.astype(np.float64),
                                    weights=top.values[b].cpu().numpy().astype(np.float64)))
        return outs
