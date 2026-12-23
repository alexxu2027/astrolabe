"""The exact version of every model and dataset, so a rerun next year loads the same files.

These are the Hugging Face commits our results were made with (read from the
local cache on 2026-12-22). Python packages are pinned by uv.lock, and the
OSV-5M baseline code by scripts/fetch_osv5m_baseline.py.
"""

MODELS = {
    "geolocal/StreetCLIP": "e3561ba2ad9bf14c9efd6b0092607b8497efbfea",
    "IDEA-Research/grounding-dino-base": "12bdfa3120f3e7ec7b434d90674b3396eccf88eb",
    "facebook/dinov2-with-registers-large": "e4c89a4e05589de9b3e188688a303d0f3c04d0f3",
    "google/siglip2-large-patch16-512": "49488218e80259885f3be61d7a9455faf833b7a8",
    "nicolas-dufour/PLONK_OSV_5M": "e23229f4dd91d52560e8827f5bb2c68257fa162f",
    "nicolas-dufour/PLONK_YFCC": "4f358d09938a89ed239a847777729e95c5d187bc",
    "osv5m/baseline": "71548b90ac4a1aa7c37839841f411a06da82b1a6",
    "openai/clip-vit-large-patch14": "32bd64288804d66eefd0ccbe215aa642df71cc41",
    "opencv/face_detection_yunet": "3cc26e7f1014a5ee5d74a42acee58bafc9d0a310",
    "timm/convnext_tiny.in12k": "231535aee93533e7da9c82ccd8804ed9e59353bf",
}
DATA = {
    "osv5m/osv5m": "cff33609b56b54d8743b7ee7a416eb8433e9a681",
    "MatchaMacchiato/img2gps3k": "44cf803b0979ca4a1ca48b0e38257b6475b10145",
    "Jia-py/G3-checkpoint": "12d886fc2a1e59b3b52821acee193084420409cc",
}


def folder(repo: str) -> str:
    """The pinned model as a local folder, for libraries that take a path but no version."""
    from huggingface_hub import snapshot_download

    return snapshot_download(repo, revision=MODELS[repo], allow_patterns=["*.json", "*.txt", "*.safetensors"])
