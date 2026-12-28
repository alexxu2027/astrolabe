"""The everyday model's view of the shop-street photos (docs/plan_spots.md): features to M:/astrolabe/features/<encoder>/spots.

First it repeats a few archive photos and stops if they don't come out as scripts/embed_photos.py saved them.

Usage: python scripts/gpu.py --ram 6 -- python scripts/embed_spots.py --set spots
"""

import argparse

import numpy as np
import torch
from read_twice import HALF, photos

from astrolabe.everyday import FEATURES, Encoder, checked, squash


def main() -> None:
    from train_everyday import Maps

    from astrolabe.everyday import RUNS
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="spots", choices=list(HALF))
    a = ap.parse_args()
    name = Maps.load(RUNS / checked()["version"] / "model.pt")[0].cfg.encoders[0]
    enc = Encoder(name)

    def embed(ids, show) -> np.ndarray:
        out = []
        for k in range(0, len(ids), 32):
            x = torch.from_numpy(np.stack([squash(show(i), enc.size) for i in ids[k:k + 32]]))
            out.append(enc(x).cpu().numpy())
        return np.concatenate(out).astype(np.float16)

    ids, show = photos("names2")
    want, old = set(ids[:32]), {}
    for f in sorted((FEATURES / name / "everyday").glob("*.npz")):
        with np.load(f) as z:
            for k in np.flatnonzero(np.isin(z["ids"], list(want))):
                old[str(z["ids"][k])] = z["x"][k].astype(np.float32)
    new = embed(ids[:32], show).astype(np.float32)
    was = np.stack([old[i] for i in ids[:32]])
    same = (new * was).sum(-1) / np.linalg.norm(new, axis=-1) / np.linalg.norm(was, axis=-1)
    print(f"32 archive photos again: likeness to the saved ones at least {same.min():.4f}")
    if same.min() < 0.99:
        raise SystemExit("the features differ from the saved ones")
    ids, show = photos(a.set)
    out = FEATURES / name / "spots"
    out.mkdir(exist_ok=True)
    np.savez(out / f"{a.set}.npz", ids=np.array(ids), x=embed(ids, show))
    print(f"{a.set}: {len(ids)} photos")


if __name__ == "__main__":
    main()
