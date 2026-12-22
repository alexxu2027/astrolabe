"""Check that our DINOv2 weights are the ones PLONK's own pipeline uses.

PLONK's pipeline gets DINOv2 ViT-L/14 with registers from torch.hub, which
runs code fetched from GitHub. We don't run that. Instead this downloads only
Meta's official weights file (the one torch.hub loads), opens it as plain data
(torch.load with weights_only=True, which cannot execute code), and compares
it tensor by tensor with the Hugging Face copy our encoder loads.

The preprocessing (square centre crop, bicubic 336, ImageNet mean/std) was
checked by reading plonk/pipe.py and plonk/utils/image_processing.py; see
astrolabe.encoders.dinov2_preprocess.

Usage: uv run python scripts/check_dinov2.py
"""

from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
URL = "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_reg4_pretrain.pth"


def main() -> None:
    dest = ROOT / "data" / "cache" / "dinov2_vitl14_reg4_pretrain.pth"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        torch.hub.download_url_to_file(URL, str(dest))  # a file download only; no code is fetched
    official = torch.load(dest, map_location="cpu", weights_only=True)

    from transformers import AutoModel

    from astrolabe.encoders import DINOV2_ID
    from astrolabe.pins import MODELS
    hf = AutoModel.from_pretrained(DINOV2_ID, revision=MODELS[DINOV2_ID]).state_dict()

    # Official name -> Hugging Face name, for a spread of layers.
    pairs = {
        "cls_token": "embeddings.cls_token",
        "register_tokens": "embeddings.register_tokens",
        "pos_embed": "embeddings.position_embeddings",
        "patch_embed.proj.weight": "embeddings.patch_embeddings.projection.weight",
        "norm.weight": "layernorm.weight",
        "norm.bias": "layernorm.bias",
    }
    for b in (0, 11, 23):
        pairs[f"blocks.{b}.mlp.fc1.weight"] = f"encoder.layer.{b}.mlp.fc1.weight"
        pairs[f"blocks.{b}.mlp.fc2.weight"] = f"encoder.layer.{b}.mlp.fc2.weight"
        pairs[f"blocks.{b}.attn.proj.weight"] = f"encoder.layer.{b}.attention.o_proj.weight"
        pairs[f"blocks.{b}.ls1.gamma"] = f"encoder.layer.{b}.layer_scale1.lambda1"

    worst = 0.0
    for a, b in pairs.items():
        x, y = official[a].float(), hf[b].float()
        if x.shape != y.shape:
            raise SystemExit(f"shape mismatch {a} {tuple(x.shape)} vs {b} {tuple(y.shape)}")
        d = (x - y).abs().max().item()
        worst = max(worst, d)
        print(f"{a:32s} max difference {d:.3g}")
    # The fused attention weights: official qkv = HF query, key, value stacked.
    for blk in (0, 23):
        qkv = official[f"blocks.{blk}.attn.qkv.weight"].float()
        hf_qkv = torch.cat([hf[f"encoder.layer.{blk}.attention.{n}_proj.weight"].float()
                            for n in ("q", "k", "v")])
        d = (qkv - hf_qkv).abs().max().item()
        worst = max(worst, d)
        print(f"blocks.{blk}.attn.qkv.weight{'':12s} max difference {d:.3g}")
    print("IDENTICAL" if worst == 0 else f"largest difference anywhere checked: {worst:.3g}")


if __name__ == "__main__":
    main()
