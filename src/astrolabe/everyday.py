"""Our own model for everyday photos: its data split, its map cells, and how its answers become maps.

Everything is counted on the same grid as the rest of the project: H3 hexagons at
resolution 3, about 12,000 km2 each. Two answers are made from an image encoder's features:

- a head that picks among map cells which are small where there are many training photos and
  large where there are few. Inside a cell the probability follows where its photos were taken;
- the most similar training photos, each spreading its weight over the hexagons around it.

They are blended, and a small background share goes to every place on Earth. Every setting is
chosen on `val`: photos by photographers the model never trained on (docs/plan_everyday.md).
"""

from __future__ import annotations

import json
import math
import zlib
from dataclasses import dataclass
from pathlib import Path

import h3
import numpy as np
import pandas as pd
import torch

from .geo import EARTH_RADIUS_KM
from .hexmap import Base, HexMap, _unit_xyz
from .trainset import BIG, drop_near_tests

RES = 3
HUB = BIG / "models" / "hub"
FEATURES = BIG / "features"
RUNS = BIG / "runs" / "everyday"

# name: (Hugging Face repo, pinned commit, timm model, input size). Both Apache-2.0, checked on their pages on 2026-12-24.
ENCODERS = {
    "siglip2": ("timm/vit_so400m_patch16_siglip_384.v2_webli", "5269a45a3c4b03a8efae511eac9bcacdf4bf55e9",
                "vit_so400m_patch16_siglip_384", 384),
    "pe": ("timm/vit_pe_core_large_patch14_336.fb", "e63206c8e3a0e9b699e40f31080eebd78fd2258e",
           "vit_pe_core_large_patch14_336", 336),
}


# ---------- photos ----------

def split_of(who: str, val: float = 0.05, dev: float = 0.05) -> str:
    """'train', 'val' or 'dev' for a photographer, always the same."""
    u = zlib.crc32(f"everyday:{who}".encode()) % 10_000 / 10_000
    return "val" if u < val else "dev" if u < val + dev else "train"


def load_road() -> pd.DataFrame:
    """The 512 px road photos: id, file, latitude, longitude, country, who, year, split."""
    import duckdb

    d = drop_near_tests(duckdb.sql(f"""
        SELECT s.id, m.latitude, m.longitude, m.country, m.creator_username AS who, year(to_timestamp(m.captured_at / 1000)) AS year,
               'train512/' || s.path AS file
        FROM read_parquet('{(BIG / "train512").as_posix()}/*.parquet') s
        JOIN read_parquet('{(BIG / "manifest").as_posix()}/*.parquet') m USING (id) ORDER BY s.id
    """).df())
    return d.assign(split=d["who"].map(split_of), kind="road")


def load_everyday() -> pd.DataFrame:
    """The Flickr photos of every finished shard, in the same columns as the road photos. See docs/data_yfcc.md.

    Their split comes with them. Train photos that look like a val or dev photo are left out once that list exists.
    """
    folder = BIG / "yfcc"
    files = sorted((folder / "shards").glob("*.parquet"))
    if not files:
        raise FileNotFoundError("no finished shard yet")
    d = pd.concat([pd.read_parquet(f, columns=["id", "person", "split", "lat", "lon", "country", "year", "shard", "offset", "size"])
                   for f in files], ignore_index=True)
    if (folder / "check" / "train_twins.parquet").exists():
        d = d[~d["id"].isin(pd.read_parquet(folder / "check" / "train_twins.parquet")["id"])]
    assert (d.groupby("person")["split"].nunique() == 1).all()
    d["file"] = [f"yfcc/shards/{s:03d}.tar:{o}:{n}" for s, o, n in zip(d["shard"], d["offset"], d["size"])]
    d = d.rename(columns={"lat": "latitude", "lon": "longitude", "person": "who"}).drop(columns=["shard", "offset", "size"])
    return d.assign(year=d["year"].astype("float"), kind="everyday").reset_index(drop=True)


def open_photo(file: str):
    """A training photo by its `file`: a path under ASTROLABE_BIG, or tar:offset:size for one inside a tar."""
    import io

    from PIL import Image

    if ".tar:" not in file:
        return Image.open(BIG / file)
    tar, offset, size = file.rsplit(":", 2)
    with open(BIG / tar, "rb") as f:
        f.seek(int(offset))
        return Image.open(io.BytesIO(f.read(int(size))))


# ---------- the encoder ----------

def squash(im, size: int) -> np.ndarray:
    """The whole photo squeezed into a square, as both encoders were trained: (size, size, 3) uint8."""
    from PIL import Image

    im.draft("RGB", (size, size))  # a faster decode for JPEGs much larger than needed; never below `size`
    return np.asarray(im.convert("RGB").resize((size, size), Image.BICUBIC))


class Encoder(torch.nn.Module):
    """A frozen encoder. For each photo: its summary vector, its mean patch, and the mean patch three quarters of the way up."""

    def __init__(self, name: str, device: str = "cuda"):
        super().__init__()
        import timm
        from huggingface_hub import snapshot_download

        tuned = None if name in ENCODERS else torch.load(RUNS / name / "lora.pt", map_location=device, weights_only=True)
        repo, commit, model, self.size = ENCODERS[tuned["encoder"] if tuned else name]
        path = Path(snapshot_download(repo, revision=commit, cache_dir=HUB, allow_patterns=["*.json", "model.safetensors"]))
        self.net = timm.create_model(model, pretrained=True, num_classes=0,
                                     pretrained_cfg_overlay={"file": str(path / "model.safetensors")}).to(device).eval()
        if tuned:  # an encoder of our own: a run of scripts/finetune_everyday.py
            add_lora(self.net, tuned["blocks"], tuned["rank"], tuned["scale"])
            missing = self.net.load_state_dict(tuned["lora"], strict=False)
            assert not missing.unexpected_keys and not any(k.endswith((".up", ".down")) for k in missing.missing_keys)
            merge_lora(self.net, tuned["blocks"])
        cfg = self.net.pretrained_cfg
        self.register_buffer("mean", torch.tensor(cfg["mean"], device=device).view(1, 3, 1, 1) * 255)
        self.register_buffer("std", torch.tensor(cfg["std"], device=device).view(1, 3, 1, 1) * 255)
        self.device, self.middle = device, round(0.75 * len(self.net.blocks)) - 1

    def prepare(self, x: torch.Tensor) -> torch.Tensor:
        """(n, size, size, 3) uint8 to the network's input."""
        return (x.to(self.device, non_blocking=True).permute(0, 3, 1, 2).float() - self.mean) / self.std

    @torch.inference_mode()
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(n, 3, width) float32."""
        with torch.autocast(self.device, dtype=torch.bfloat16, enabled=self.device == "cuda"):
            tokens, mids = self.net.forward_intermediates(self.prepare(x), indices=[self.middle], output_fmt="NLC", norm=False)
            top = self.net.forward_head(tokens, pre_logits=True)
        skip = self.net.num_prefix_tokens
        return torch.stack([top.float(), tokens[:, skip:].float().mean(1), mids[0].float().mean(1)], 1)


def side_by_side(vectors: list[torch.Tensor]) -> torch.Tensor:
    """Features next to each other as float16, each vector scaled to the same average size, so none drowns the others."""
    return torch.cat([(torch.nn.functional.normalize(v.float(), dim=1) * math.sqrt(v.shape[1])).half() for v in vectors], 1)


# ---------- cells ----------

def cell_index() -> tuple[np.ndarray, dict[str, int]]:
    """Every hexagon on Earth in a fixed order, and each one's place in it."""
    cells = np.array(sorted(c for r0 in h3.get_res0_cells() for c in h3.cell_to_children(r0, RES)))
    return cells, {c: i for i, c in enumerate(cells)}


def rows_of(lats, lons, index: dict[str, int]) -> np.ndarray:
    return np.array([index[h3.latlng_to_cell(a, b, RES)] for a, b in zip(lats, lons)], dtype=np.int64)


def adaptive_cells(rows: np.ndarray, cells: np.ndarray, most: int, least: int) -> np.ndarray:
    """A class for every hexagon (-1: none), from the training photos' hexagons.

    An H3 cell with more than `most` photos is divided into its seven children, down to single
    hexagons. Pieces with fewer than `least` photos are joined with their neighbours under the same parent.
    """
    n = np.bincount(rows, minlength=len(cells))
    place = {c: i for i, c in enumerate(cells)}
    out, made = np.full(len(cells), -1, dtype=np.int64), 0

    def visit(cell: str, res: int) -> list[int]:
        """Makes classes below `cell`; returns the hexagons left over, too few photos to be one."""
        nonlocal made
        below = [place[c] for c in h3.cell_to_children(cell, RES)] if res < RES else [place[cell]]
        total = n[below].sum()
        if total == 0:
            return below
        left = below
        if total > most and res < RES:
            left = [i for child in h3.cell_to_children(cell, res + 1) for i in visit(child, res + 1)]
        if n[left].sum() >= least:
            out[left] = made
            made += 1
            return []
        return left

    for c in sorted(h3.get_res0_cells()):
        left = visit(c, 0)
        if n[left].sum() > 0:  # a lonely continent-sized remainder still gets a class
            out[left] = made
            made += 1
    return out


def spread_matrix(class_of: np.ndarray, rows: np.ndarray, base_values: np.ndarray, smooth: float) -> torch.Tensor:
    """(classes, hexagons), sparse: how a class's probability is shared among its hexagons.

    By the number of training photos in each, plus `smooth` photos spread the way the background is.
    """
    ok = np.flatnonzero(class_of >= 0)
    n = np.bincount(rows, minlength=len(class_of)).astype(float)
    land = base_values / base_values.max()
    v = (n + smooth * land)[ok]
    v /= np.bincount(class_of[ok], weights=v)[class_of[ok]]
    return torch.sparse_coo_tensor(np.stack([class_of[ok], ok]), v, (class_of.max() + 1, len(class_of)),
                                   dtype=torch.float32, check_invariants=True).coalesce()


def kernel_matrix(cells: np.ndarray, index: dict[str, int], km: float) -> torch.Tensor:
    """(hexagons, hexagons), sparse: a photo in one hexagon counts for those around it, less with distance. Rows sum to 1."""
    xyz = _unit_xyz(*np.array([h3.cell_to_latlng(c) for c in cells]).T)
    k = int(np.ceil(3 * km / (np.sqrt(3) * h3.average_hexagon_edge_length(RES, unit="km")))) + 1
    disks = [[index[c] for c in h3.grid_disk(cell, k)] for cell in cells]
    i = np.repeat(np.arange(len(cells)), [len(d) for d in disks])
    j = np.concatenate(disks)
    d = EARTH_RADIUS_KM * np.arccos(np.clip((xyz[i] * xyz[j]).sum(1), -1, 1))
    v = np.where(d <= 3 * km, np.exp(-0.5 * (d / km) ** 2), 0.0)
    v /= np.bincount(i, weights=v)[i]
    keep = v > 0
    return torch.sparse_coo_tensor(np.stack([i[keep], j[keep]]), v[keep], (len(cells),) * 2, dtype=torch.float32,
                                   check_invariants=True).coalesce()


def soft_targets(centres: np.ndarray, km: float) -> torch.Tensor:
    """(classes, classes): how much a photo of one class also counts for the others, by distance. km = 0: not at all."""
    if km <= 0:
        return torch.eye(len(centres))
    xyz = torch.tensor(_unit_xyz(centres[:, 0], centres[:, 1]), dtype=torch.float32)
    d = EARTH_RADIUS_KM * torch.arccos((xyz @ xyz.T).clamp(-1, 1))
    d.fill_diagonal_(0)
    return torch.softmax(-d / km, dim=1)


# ---------- the head ----------

class Head(torch.nn.Module):
    """From features to map cells, and to countries as a second task that is only used in training."""

    def __init__(self, width: int, classes: int, countries: int, hidden: int = 1024, drop: float = 0.3):
        super().__init__()
        self.body = torch.nn.Sequential(torch.nn.LayerNorm(width), torch.nn.Dropout(drop), torch.nn.Linear(width, hidden),
                                        torch.nn.GELU(), torch.nn.Dropout(drop)) if hidden else torch.nn.Sequential(
                                            torch.nn.LayerNorm(width), torch.nn.Dropout(drop))
        self.cells = torch.nn.Linear(hidden or width, classes)
        self.countries = torch.nn.Linear(hidden or width, countries)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.body(x)
        return self.cells(h), self.countries(h)


# ---------- nearest neighbours ----------

@torch.no_grad()
def neighbours(query: torch.Tensor, gallery: torch.Tensor, k: int, skip_who: tuple | None = None,
               batch: int = 512) -> tuple[torch.Tensor, torch.Tensor]:
    """The k most similar gallery photos: similarities and places in the gallery. Both sets must have length-1 rows.

    skip_who: (photographer of each query, of each gallery photo) as numbers; a photographer's own photos are left out.
    """
    sims, idx = [], []
    for i in range(0, len(query), batch):
        s = query[i:i + batch].float() @ gallery.T.float()
        if skip_who is not None:
            s[skip_who[0][i:i + batch, None] == skip_who[1][None]] = -1
        v, j = s.topk(k, dim=1)
        sims.append(v)
        idx.append(j)
    return torch.cat(sims), torch.cat(idx)


def neighbour_maps(sims: torch.Tensor, rows: torch.Tensor, kernel: torch.Tensor, temperature: float) -> torch.Tensor:
    """(photos, hexagons). rows: the hexagon of each neighbour."""
    w = torch.softmax(sims / temperature, dim=1)
    p = torch.zeros(len(sims), kernel.shape[0], device=sims.device).scatter_add_(1, rows, w)
    return torch.sparse.mm(kernel.t(), p.t()).t()


# ---------- maps ----------

@dataclass
class Grid:
    """The hexagons, the background over them, and the countries they belong to."""

    cells: np.ndarray
    index: dict[str, int]
    base: Base
    values: np.ndarray  # the background's value per hexagon; sums to 1
    codes: np.ndarray
    owner: torch.Tensor  # (countries, hexagons), sparse; a border hexagon is shared evenly
    xyz: np.ndarray

    @classmethod
    def make(cls, base: Base, country_cells: dict[str, set[str]]) -> Grid:
        cells, index = cell_index()
        codes = np.array(sorted(country_cells))
        i = np.concatenate([np.full(len(country_cells[c]), k) for k, c in enumerate(codes)])
        j = np.array([index[c] for code in codes for c in country_cells[code]])
        v = 1.0 / np.bincount(j, minlength=len(cells))[j]
        owner = torch.sparse_coo_tensor(np.stack([i, j]), v, (len(codes), len(cells)), dtype=torch.float32, check_invariants=True)
        xyz = _unit_xyz(*np.array([h3.cell_to_latlng(c) for c in cells]).T)
        return cls(cells, index, base, base.values(cells), codes, owner.coalesce(), xyz)

    @classmethod
    def today(cls) -> Grid:
        """The grid today's combined map uses."""
        from .borders import Borders
        from .datasets import ROOT

        raw = json.loads((ROOT / "results" / "fusion_model.json").read_text(encoding="utf-8"))
        assert raw["res"] == RES
        cells = Borders().cells(RES)
        return cls.make(Base(RES, frozenset().union(*cells.values()), sea_share=raw["sea_share"]), cells)


def to_hexmap(p: np.ndarray, background: float, grid: Grid, base: Base | None = None, share: float = 0.999) -> HexMap:
    """One photo's probabilities per hexagon (before the background) as a HexMap.

    Only the hexagons holding `share` of the probability are named; the rest joins the background.
    """
    order = np.argsort(-p, kind="stable")
    cum = np.cumsum(p[order])
    order = order[:int(np.searchsorted(cum, share * cum[-1])) + 1]
    order = order[p[order] > 0]
    probs = p[order].astype(float) / cum[-1] * (1 - background)
    base = base or grid.base
    total = probs + (1 - probs.sum()) * base.values(grid.cells[order])
    o = np.argsort(-total, kind="stable")
    return HexMap(res=RES, cells=grid.cells[order][o], probs=probs[o], background=float(1 - probs.sum()), base=base)


# ---------- the version in use ----------

TRY = 1  # which version of docs/plan_everyday.md is in use


def checked() -> dict:
    """The version in use: its name and settings, from its cheap check. Refuses one that didn't pass."""
    from .datasets import ROOT

    f = ROOT / "results" / f"everyday_worth_B{TRY}.json"
    check = json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}
    if not check.get("passes"):
        raise SystemExit("The everyday model hasn't passed the cheap check, so test photos are off limits.")
    return check


class LiveEveryday:
    """The version in use, for a new photo: the same map scripts/predict_everyday.py gives a test photo.

    Only the head is used, as version 1 gives the nearest neighbours no weight. That keeps the training photos'
    features out of memory.
    """

    def __init__(self, base: Base, country_cells: dict[str, set[str]], device: str = "cpu"):
        import yaml

        check = checked()
        ck = torch.load(RUNS / check["version"] / "model.pt", map_location="cpu", weights_only=True, mmap=True)
        cfg, self.settings = yaml.safe_load(ck["cfg"]), ck["settings"]
        if self.settings != check["settings"] or len(cfg["encoders"]) != 1 or self.settings["mix"] != 1:
            raise RuntimeError("this is not the version that was checked, or it needs the nearest neighbours")
        self.grid, self.layers, self.device = Grid.make(base, country_cells), cfg["layers"], device
        self.spread = spread_matrix(ck["class_of"].numpy(), ck["gallery_rows"].numpy(), self.grid.values, cfg["smooth"]).t().to(device)
        w = ck["head"]
        self.head = Head(w["body.0.weight"].numel(), len(ck["centres"]), len(w["countries.weight"]), cfg["hidden"], cfg["drop"])
        self.head.load_state_dict(w)
        self.head = self.head.to(device).eval()
        self.encoder = Encoder(cfg["encoders"][0], device)

    @torch.inference_mode()
    def __call__(self, photo) -> dict:
        """The photo's map as a clue for the fusion (sources.load_everyday_maps)."""
        x = self.encoder(torch.from_numpy(squash(photo, self.encoder.size).copy())[None])
        z = self.head(side_by_side([x[:, k] for k in self.layers]).float())[0].float()
        p = torch.sparse.mm(self.spread, torch.softmax(z / self.settings["head_t"], 1).T)[:, 0].cpu().numpy()
        m = to_hexmap(p, self.settings["background"], self.grid)
        return {"cells": m.cells.astype(str), "probs": m.probs, "background": m.background}


# ---------- scoring ----------

@torch.no_grad()
def score_maps(p: torch.Tensor, truth: torch.Tensor, lat, lon, grid: Grid) -> pd.DataFrame:
    """Per photo, from full maps (background included): log score, top country and its probability, miss in km."""
    from .geo import haversine_km

    top = p.argmax(1).cpu().numpy()
    owner = grid.owner.to(p.device)
    c = torch.sparse.mm(owner, p.t()).t()
    v, k = c.max(1)
    centre = np.array([h3.cell_to_latlng(x) for x in grid.cells[top]])
    km = haversine_km(np.asarray(lat, float), np.asarray(lon, float), centre[:, 0], centre[:, 1])
    return pd.DataFrame({"log_score": p[torch.arange(len(p)), truth].log().cpu().numpy(), "country_guess": grid.codes[k.cpu().numpy()],
                         "sure": v.cpu().numpy(), "km": km})


# ---------- fine-tuning ----------

class LoRA(torch.nn.Module):
    """A frozen linear layer plus a small trained correction of low rank, which starts at zero."""

    def __init__(self, layer: torch.nn.Linear, rank: int, scale: float, drop: float = 0.0):
        super().__init__()
        self.layer, self.scale, self.drop = layer.requires_grad_(False), scale, torch.nn.Dropout(drop)
        where = {"device": layer.weight.device, "dtype": torch.float32}
        self.down = torch.nn.Parameter(torch.randn(rank, layer.in_features, **where) / layer.in_features ** 0.5)
        self.up = torch.nn.Parameter(torch.zeros(layer.out_features, rank, **where))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layer(x) + self.scale * (self.drop(x) @ self.down.T @ self.up.T)

    @torch.no_grad()
    def merged(self) -> torch.nn.Linear:
        self.layer.weight += self.scale * (self.up @ self.down).to(self.layer.weight.dtype)
        return self.layer


def _swap(net: torch.nn.Module, blocks: int, make) -> None:
    """Replaces the linear layers of the last `blocks` blocks and of the pooling with make(layer)."""
    parts = [*net.blocks[len(net.blocks) - blocks:], *([net.attn_pool] if getattr(net, "attn_pool", None) is not None else [])]
    for part in parts:
        for name, layer in list(part.named_modules()):
            if type(layer) in (torch.nn.Linear, LoRA) and not name.endswith(".layer"):
                parent, _, leaf = name.rpartition(".")
                setattr(part.get_submodule(parent), leaf, make(layer))


def add_lora(net: torch.nn.Module, blocks: int, rank: int, scale: float, drop: float = 0.0) -> list[torch.nn.Parameter]:
    """Freezes the network, adds trainable corrections, and returns them."""
    net.requires_grad_(False)
    _swap(net, blocks, lambda layer: LoRA(layer, rank, scale, drop))
    return [p for p in net.parameters() if p.requires_grad]


def merge_lora(net: torch.nn.Module, blocks: int) -> None:
    """Folds the corrections into the layers, so the network has its old shape and speed again."""
    _swap(net, blocks, lambda layer: layer.merged() if isinstance(layer, LoRA) else layer)


def lora_state(net: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {k: p.detach().cpu().clone() for k, p in net.named_parameters() if k.endswith((".down", ".up"))}
