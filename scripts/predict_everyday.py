"""Our everyday-photo model's map for every photo of a test set, for the fusion. Scores nothing. Local only.

Writes data/blurred/everyday/<dataset>.npz: per photo, the hexagons it names, their probabilities and its background.
Refuses unless the version has passed the cheap check on the tune halves (docs/plan_everyday.md).

Usage: python scripts/gpu.py --card 5 --ram 6 -- python scripts/predict_everyday.py --dataset {osv5m,im2gps3k}
"""

import argparse
import json

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from train_everyday import Maps, scaled

from astrolabe.datasets import BLURRED, DATASETS, ROOT, SEALED, Photos, get
from astrolabe.everyday import FEATURES, RUNS, Encoder, squash, to_hexmap

TRY = 1  # which version of docs/plan_everyday.md is in use


class All(Dataset):
    def __init__(self, name: str, size: int):
        ds = get(name)
        s = pd.read_csv(ds.sample, dtype={"id": str}, keep_default_na=False)
        self.ids, self.paths, self.photos, self.size = s["id"].tolist(), s["path"].tolist(), Photos(ds), size

    def __len__(self) -> int:
        return len(self.ids)

    def __getitem__(self, i: int):
        return torch.from_numpy(squash(self.photos.open(self.ids[i], self.paths[i]), self.size).copy())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=[*DATASETS, *SEALED])
    name = ap.parse_args().dataset
    f = ROOT / "results" / f"everyday_worth_B{TRY}.json"
    check = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    if not check.get("passes"):
        raise SystemExit("The everyday model hasn't passed the cheap check, so test photos are off limits.")
    m, s = Maps.load(RUNS / check["version"] / "model.pt")
    if s != check["settings"] or len(m.cfg.encoders) != 1:
        raise SystemExit("this is not the version that was checked")
    torch.set_float32_matmul_precision("high")
    enc = Encoder(m.cfg.encoders[0])
    data = All(name, enc.size)
    x = torch.cat([enc(b).cpu() for b in DataLoader(data, batch_size=32, num_workers=3, pin_memory=True)]).half()
    del enc
    torch.cuda.empty_cache()
    if name in DATASETS:  # the tune photos must get the features they were checked with
        with np.load(FEATURES / m.cfg.encoders[0] / "tune" / f"{name}.npz") as z:
            at = {p: i for i, p in enumerate(data.ids)}
            old, new = torch.from_numpy(z["x"]).float(), x[[at[p] for p in z["ids"].tolist()]].float()
        near = torch.nn.functional.cosine_similarity(old, new, dim=2).min()
        print(f"{name}: lowest likeness to the features of the check {near:.6f}")
        assert near > 0.999
    cells, probs, back = [], [], []
    with torch.no_grad():
        ans = m.answers(scaled([x[:, k] for k in m.cfg.layers]))
        for i in range(0, len(x), 128):
            for row in m.full(ans, {**s, "background": 0.0}, slice(i, i + 128)).cpu().numpy():
                h = to_hexmap(row, s["background"], m.grid)
                cells.append(h.cells.astype(str))
                probs.append(h.probs)
                back.append(h.background)
    out = BLURRED / "everyday" / f"{name}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, ids=np.array(data.ids, dtype=str), start=np.cumsum([0, *map(len, cells)]), cells=np.concatenate(cells),
                        probs=np.concatenate(probs), background=np.array(back))
    print(f"{name}: {len(back):,} photos, {np.mean([len(c) for c in cells]):.0f} hexagons each on average")


if __name__ == "__main__":
    main()
