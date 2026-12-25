"""Train the everyday model's head on frozen features and blend it with nearest neighbours.

Settings: conf/everyday.yaml (Hydra). Curves: TensorBoard, under ASTROLABE_BIG/runs/everyday/<name>.
Needs the features from scripts/embed_photos.py. The three numbers that turn answers into maps
(how sure, how to blend, how much background) are fitted on val at the end, and so is every
other choice; `dev` is only scored with +dev=true, once per finished version.

Usage: python scripts/gpu.py --card 3 -- python scripts/train_everyday.py [key=value ...]
"""

import copy
import itertools
import json
import math
import time

import hydra
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch.utils.tensorboard import SummaryWriter

from astrolabe.calibrate import calibration_gap
from astrolabe.everyday import (
    FEATURES,
    RUNS,
    Grid,
    Head,
    adaptive_cells,
    kernel_matrix,
    load_everyday,
    load_road,
    neighbour_maps,
    neighbours,
    rows_of,
    score_maps,
    soft_targets,
    split_of,
    spread_matrix,
)
from astrolabe.keep import gain

DEV = "cuda" if torch.cuda.is_available() else "cpu"
MOST_PER_PERSON = 50  # val and dev photos per photographer, so that one busy driver doesn't decide


class Bank:
    """The photos that have features from every encoder asked for, and those features."""

    def __init__(self, encoders, layers, kinds=("road", "everyday"), limit: int | None = None):
        frames = []
        for kind in kinds:
            try:
                frames.append(load_road() if kind == "road" else load_everyday())
            except FileNotFoundError:
                print(f"no {kind} photos yet", flush=True)
        df = pd.concat(frames, ignore_index=True)
        ids, parts = None, {}
        for e in encoders:
            got_ids, got = [], []
            for kind in df["kind"].unique():
                for f in sorted((FEATURES / e / kind).glob("*.npz")):
                    if f.name.endswith(".tmp.npz"):
                        continue
                    with np.load(f) as z:
                        got_ids.append(z["ids"])
                        got.append(z["x"][:, list(layers)])
            parts[e] = (pd.Index(np.concatenate(got_ids)), np.concatenate(got))
            ids = parts[e][0] if ids is None else ids.intersection(parts[e][0])
        self.missing = int((~df["id"].isin(ids)).sum())  # photos without features from every encoder
        self.found = len(df) - self.missing
        df = df[df["id"].isin(ids)].reset_index(drop=True)
        assert df["id"].is_unique
        # The same few photos of a busy photographer every time: the order comes from the photo's id.
        rank = df.assign(h=pd.util.hash_array(df["id"].to_numpy(dtype=object))).sort_values("h").groupby("who").cumcount()
        df = df[(df["split"] == "train") | (rank.sort_index() < MOST_PER_PERSON)].reset_index(drop=True)
        if limit:
            df = df.sample(limit, random_state=0).reset_index(drop=True)
        road = df[df["kind"] == "road"]
        assert (road["who"].map(split_of) == road["split"]).all() and (df.groupby(["kind", "who"])["split"].nunique() == 1).all()
        self.df, self.layers = df, list(layers)
        self.x = {e: torch.from_numpy(x[i.get_indexer(df["id"])]) for e, (i, x) in parts.items()}

    def features(self, encoders, layers) -> torch.Tensor:
        """(photos, width) float16. Every vector gets the same average size, so none drowns the others."""
        return scaled([self.x[e][:, self.layers.index(k)] for e in encoders for k in layers])


def scaled(vectors: list[torch.Tensor]) -> torch.Tensor:
    """Features side by side, each vector scaled to the same average size."""
    return torch.cat([(F.normalize(v.to(DEV).float(), dim=1) * math.sqrt(v.shape[1])).half() for v in vectors], 1)


def whitener(x: torch.Tensor, dims: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and matrix that keep the `dims` strongest directions and even them out, from training photos."""
    pick = torch.randperm(len(x), generator=torch.Generator().manual_seed(0))[:50_000].to(x.device)
    s = x[pick].float()
    mean = s.mean(0)
    val, vec = torch.linalg.eigh((s - mean).T @ (s - mean) / len(s))
    return mean, vec[:, -dims:] / (val[-dims:] + 1e-2 * val[-dims:].mean()).sqrt()


def project(x: torch.Tensor, how) -> torch.Tensor:
    if how is None:
        return F.normalize(x.float(), dim=1).half()
    return torch.cat([F.normalize((b.float() - how[0]) @ how[1], dim=1).half() for b in x.split(16384)])


def train_head(x, df, tr, class_row, cfg, centres, n_countries, country, tb) -> Head:
    """AdamW, warm-up and cosine, soft targets by distance, a moving average of the weights at the end."""
    torch.manual_seed(cfg.seed)
    head = Head(x.shape[1], len(centres), n_countries, cfg.hidden, cfg.drop).to(DEV)
    ema = copy.deepcopy(head).eval()
    soft = soft_targets(centres, cfg.soft_km).to(DEV)
    opt = torch.optim.AdamW(head.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, fused=DEV == "cuda")
    steps = max(1, len(tr) // cfg.batch)
    total, warm = steps * cfg.epochs, max(1, int(cfg.warmup * steps * cfg.epochs))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda i: min((i + 1) / warm, 0.5 * (1 + math.cos(math.pi * min(1, max(0, i - warm) / max(1, total - warm))))))
    road = (df["kind"].to_numpy()[tr] == "road").astype(float)
    w = np.ones(len(tr))
    if cfg.road_share is not None and 0 < road.sum() < len(road):
        w = road * cfg.road_share / road.sum() + (1 - road) * (1 - cfg.road_share) / (1 - road).sum()
    w = torch.tensor(w, device=DEV, dtype=torch.float32)
    tr_t = torch.tensor(tr, device=DEV)
    g = torch.Generator(DEV).manual_seed(cfg.seed)
    rng, step = np.random.default_rng(cfg.seed), 0
    for epoch in range(cfg.epochs):
        head.train()
        loss_sum = 0.0
        order = torch.multinomial(w, steps * cfg.batch, replacement=True, generator=g) if len(torch.unique(w)) > 1 else \
            torch.randperm(len(tr), generator=g, device=DEV)[:steps * cfg.batch]
        for i in tr_t[order].split(cfg.batch):
            with torch.autocast(DEV, dtype=torch.bfloat16, enabled=DEV == "cuda"):
                xi, ti, ci = x[i].float(), soft[class_row[i]], F.one_hot(country[i], n_countries).float()
                if cfg.mixup:  # blends of two photos with blended answers: harder to learn by heart
                    m, j = rng.beta(cfg.mixup, cfg.mixup), torch.randperm(len(i), generator=g, device=DEV)
                    xi, ti, ci = (m * v + (1 - m) * v[j] for v in (xi, ti, ci))
                a, b = head(xi)
            loss = -(ti * F.log_softmax(a.float(), 1)).sum(1).mean()
            loss = loss + cfg.country_weight * F.cross_entropy(b.float(), ci)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            d = min(cfg.ema, (1 + step) / (10 + step))
            with torch.no_grad():
                for p, q in zip(ema.parameters(), head.parameters()):
                    p.lerp_(q, 1 - d)
            loss_sum += loss.detach()
        mean = float(loss_sum) / steps
        if not math.isfinite(mean):
            raise SystemExit("loss is not finite")
        if tb:
            tb.add_scalar("train/loss", mean, epoch)
    return ema


@torch.no_grad()
def logits(head: Head, x: torch.Tensor) -> torch.Tensor:
    return torch.cat([head(b.float())[0] for b in x.split(8192)]).float()


class Maps:
    """Everything needed to turn features into maps; built from training photos only."""

    def __init__(self, bank: Bank, cfg, grid: Grid, kernel: torch.Tensor, tb=None, use=None):
        df, self.cfg, self.grid, self.kernel = bank.df, cfg, grid, kernel
        self.x = bank.features(cfg.encoders, cfg.layers)
        self.rows = rows_of(df["latitude"], df["longitude"], grid.index) if "row" not in df else df["row"].to_numpy()
        tr = np.flatnonzero((df["split"] == "train") & (True if use is None else df["kind"].isin(use)))
        self.train = tr
        self.class_of = adaptive_cells(self.rows[tr], grid.cells, cfg.most, cfg.least)
        cls = self.class_of[self.rows]
        n = np.bincount(cls[tr], minlength=self.class_of.max() + 1)
        lat, lon = df["latitude"].to_numpy()[tr], df["longitude"].to_numpy()[tr]
        xyz = np.stack([np.cos(np.radians(lat)) * np.cos(np.radians(lon)), np.cos(np.radians(lat)) * np.sin(np.radians(lon)),
                        np.sin(np.radians(lat))], 1)
        c = np.stack([np.bincount(cls[tr], weights=xyz[:, k], minlength=len(n)) for k in range(3)], 1)
        self.centres = np.degrees(np.stack([np.arctan2(c[:, 2], np.hypot(c[:, 0], c[:, 1])), np.arctan2(c[:, 1], c[:, 0])], 1))
        self.spread = spread_matrix(self.class_of, self.rows[tr], grid.values, cfg.smooth).to(DEV)
        codes = pd.Categorical(df["country"], categories=sorted(df["country"].iloc[tr].unique()))
        self.head_countries = list(codes.categories)
        country = torch.tensor(np.maximum(codes.codes, 0), device=DEV, dtype=torch.long)  # only used for training photos
        self.head = train_head(self.x, df, tr, torch.tensor(np.maximum(cls, 0), device=DEV), cfg, self.centres,
                               len(codes.categories), country, tb)
        self.how = whitener(self.x[torch.tensor(tr, device=DEV)], cfg.whiten) if cfg.whiten else None
        self.gallery = project(self.x[torch.tensor(tr, device=DEV)], self.how)
        self.gallery_rows = torch.tensor(self.rows[tr], device=DEV)
        self.who = torch.tensor(pd.factorize(df["who"])[0], device=DEV)

    def save(self, file, settings: dict) -> None:
        torch.save({"head": self.head.state_dict(), "how": self.how, "class_of": torch.tensor(self.class_of),
                    "centres": torch.tensor(self.centres), "gallery": self.gallery, "gallery_rows": self.gallery_rows, "settings": settings,
                    "countries": self.head_countries,
                    "cfg": OmegaConf.to_yaml(self.cfg)}, file)

    @classmethod
    def load(cls, file) -> tuple["Maps", dict]:
        """A finished model, ready for new photos: answers() and full() work, the training photos aren't needed."""
        ck = torch.load(file, map_location=DEV, weights_only=True)
        m = cls.__new__(cls)
        m.cfg = OmegaConf.create(ck["cfg"])
        m.grid, m.kernel = prepare(m.cfg.kernel_km)
        m.how, m.class_of, m.gallery, m.gallery_rows = ck["how"], ck["class_of"].cpu().numpy(), ck["gallery"], ck["gallery_rows"]
        m.spread = spread_matrix(m.class_of, m.gallery_rows.cpu().numpy(), m.grid.values, m.cfg.smooth).to(DEV)
        w = ck["head"]
        m.head = Head(w["body.0.weight"].numel(), len(ck["centres"]), len(w["countries.weight"]), m.cfg.hidden, m.cfg.drop).to(DEV).eval()
        m.head.load_state_dict(w)
        m.head_countries = ck.get("countries")  # which country each of the head's numbers is; older files lack it
        return m, ck["settings"]

    def answers(self, x: torch.Tensor, who=None):
        """Head logits, neighbour similarities and the neighbours' hexagons."""
        skip = None if who is None else (who, self.who[torch.tensor(self.train, device=DEV)])
        s, j = neighbours(project(x, self.how), self.gallery, self.cfg.k, skip)
        return logits(self.head, x), s, self.gallery_rows[j]

    def true_parts(self, ans, truth: np.ndarray):
        """What is needed to score the true hexagon under any settings: per class, and per neighbour."""
        z, _, r = ans
        at = torch.tensor(truth, device=DEV)
        per_class = torch.sparse.mm(self.spread, torch.zeros(len(self.grid.cells), len(at), device=DEV)
                                    .index_put_((at, torch.arange(len(at), device=DEV)), torch.ones(len(at), device=DEV))).T
        from scipy import sparse

        if not hasattr(self, "csr"):
            i, v = self.kernel.indices().cpu().numpy(), self.kernel.values().cpu().numpy()
            self.csr = sparse.csr_matrix((v, (i[0], i[1])), shape=self.kernel.shape)
        near = np.asarray(self.csr[r.cpu().numpy().ravel(), np.repeat(truth, r.shape[1])]).reshape(r.shape)
        return per_class, torch.tensor(near, device=DEV)

    def tune(self, ans, truth: np.ndarray) -> dict:
        """Head temperature, neighbour temperature, blend and background with the best mean log score."""
        z, s, _ = ans
        per_class, near = self.true_parts(ans, truth)
        base = torch.tensor(self.grid.values[truth], device=DEV, dtype=torch.float32)
        ts = [0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4, 1.6, 1.9, 2.3]
        h = {t: (torch.softmax(z / t, 1) * per_class).sum(1) for t in ts}
        n = {t: (torch.softmax(s / t, 1) * near).sum(1) for t in [0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08, 0.12, 0.2]}
        best = (-1e9, None)
        alone = {"head": -1e9, "neighbours": -1e9}
        for (th, a), (tn, b) in itertools.product(h.items(), n.items()):
            for mix in np.linspace(0, 1, 11):
                p = mix * a + (1 - mix) * b
                for bg in (0.002, 0.005, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.2, 0.3):
                    v = float(((1 - bg) * p + bg * base).log().mean())
                    if v > best[0]:
                        best = (v, {"head_t": th, "near_t": tn, "mix": float(mix), "background": bg})
                    if mix in (0, 1):
                        kind = "head" if mix else "neighbours"
                        alone[kind] = max(alone[kind], v)
        return {"log_score": best[0], **best[1], "alone": alone}

    def full(self, ans, s: dict, i=slice(None)) -> torch.Tensor:
        """(photos, hexagons): the blended maps, background included."""
        z, sim, r = (a[i] for a in ans)
        p = s["mix"] * torch.sparse.mm(self.spread.t(), torch.softmax(z / s["head_t"], 1).T).T
        if s["mix"] < 1:
            p = p + (1 - s["mix"]) * neighbour_maps(sim, r, self.kernel, s["near_t"])
        return (1 - s["background"]) * p + s["background"] * torch.tensor(self.grid.values, device=DEV, dtype=torch.float32)

    def score(self, ans, s: dict, d: pd.DataFrame, truth: np.ndarray) -> pd.DataFrame:
        out = []
        for i in range(0, len(d), 256):
            at = slice(i, i + 256)
            out.append(score_maps(self.full(ans, s, at), torch.tensor(truth[at], device=DEV), d["latitude"].iloc[at],
                                  d["longitude"].iloc[at], self.grid))
        out = pd.concat(out, ignore_index=True)
        out["right"] = out["country_guess"].to_numpy() == d["country"].to_numpy()
        return pd.concat([d.reset_index(drop=True), out], axis=1)


def summary(r: pd.DataFrame, common: set[str]) -> dict:
    """The numbers of docs/plan_everyday.md for one kind of photo, with ranges that redraw countries and photographers."""
    def rng(v):
        g = gain(np.zeros(len(r)), v.astype(float), r["country"], r["who"])
        return [round(g[k], 4) for k in ("gain", "low", "high")]

    part = lambda g: {k: {"photos": len(q), "right": round(q["right"].mean(), 3), "log_score": round(q["log_score"].mean(), 3),
                          "median_km": round(q["km"].median())} for k, q in r.groupby(g) if len(q) >= 30}
    years = pd.cut(r["year"].fillna(0), [0, 2006, 2008, 2010, 2012, 2014, 2016, 2018, 2020, 2100],
                   labels=["to 2006", "2007-08", "2009-10", "2011-12", "2013-14", "2015-16", "2017-18", "2019-20", "2021 on"])
    quarter = pd.qcut(r["sure"].rank(method="first"), 4, labels=["1 least sure", "2", "3", "4 most sure"]).astype(str)
    more = {"by_certainty": {k: v | {"said": round(r["sure"][quarter == k].mean(), 3)} for k, v in part(quarter.to_numpy()).items()}}
    if (RUNS / "looked_at.csv").exists():  # 200 val photos looked at by eye, before any score, for whether they show a place at all
        eye = r["id"].map(pd.read_csv(RUNS / "looked_at.csv", dtype={"id": str}).set_index("id")["shows_place"])
        if eye.notna().sum() >= 30:
            more["by_eye"] = {("a place" if k else "no place"): {"photos": len(q)} | {
                n: round(q[c].mean(), 3) for n, c in (("right", "right"), ("said", "sure"), ("log_score", "log_score"))}
                for k, q in r.groupby(eye)}
    return {**more, "photos": len(r), "right": rng(r["right"]), "log_score": rng(r["log_score"]), "median_km": round(r["km"].median(), 1),
            "within_200_km": round((r["km"] < 200).mean(), 3), "calibration_gap": round(calibration_gap(r["sure"], r["right"]), 4),
            "right_by_country_average": round(r.groupby("country")["right"].mean().mean(), 3),
            "by_year": part(years.astype(str)), "by_group": part(np.where(r["country"].isin(common), "common", "rare"))}


def baselines(m: Maps, x, d, truth) -> dict:
    """Knowing only where training photos were taken; and copying the single most similar training photo."""
    share = np.bincount(m.rows[m.train], minlength=len(m.grid.cells)).astype(np.float32)
    p = torch.sparse.mm(m.kernel.t(), torch.tensor(share / share.sum(), device=DEV)[:, None])[:, 0]
    base = torch.tensor(m.grid.values, device=DEV, dtype=torch.float32)
    p = 0.95 * p + 0.05 * base
    top = m.grid.codes[int(torch.sparse.mm(m.grid.owner.to(DEV), p[:, None]).argmax())]
    j = neighbours(project(x, m.how), m.gallery, 1)[1][:, 0].cpu().numpy()
    near = m.countries[m.train][j]
    return {"places_only": {"log_score": round(float(p[torch.tensor(truth, device=DEV)].log().mean()), 3),
                            "right": round(float((d["country"] == top).mean()), 3)},
            "nearest_photo": {"right": round(float((near == d["country"].to_numpy()).mean()), 3)}}


def run(bank: Bank, cfg, grid: Grid, kernel, tb=None, use=None, dev: bool = False, full: bool = True) -> tuple[dict, Maps, dict]:
    t = time.time()
    m = Maps(bank, cfg, grid, kernel, tb, use)
    m.countries = bank.df["country"].to_numpy()
    df, out = bank.df, {"train_photos": len(m.train), "classes": len(m.centres)}
    kinds = [k for k in ("everyday", "road") if ((df["kind"] == k) & (df["split"] == "val")).any()]
    target = cfg.target if cfg.target in kinds else kinds[0]
    pick = lambda split, kind: np.flatnonzero((df["split"] == split) & (df["kind"] == kind))
    ans, details = {}, {}
    for k in kinds:
        i = pick("val", k)
        ans[k] = m.answers(m.x[torch.tensor(i, device=DEV)])
        out[k] = {"tuned_on_itself": m.tune(ans[k], m.rows[i])}
    s = out["settings"] = {a: b for a, b in out[target]["tuned_on_itself"].items() if a not in ("alone", "log_score")}
    counts = df.iloc[m.train]["country"].value_counts()
    common = set(counts.index[:30])
    for k in kinds:
        i = pick("val", k)
        r = m.score(ans[k], s, df.iloc[i], m.rows[i])
        # The gap: training photos, with the photographer's own photos left out of the neighbours.
        j = np.random.default_rng(0).permutation(np.intersect1d(m.train, pick("train", k)))[:5000]
        jt = torch.tensor(j, device=DEV)
        seen = m.answers(m.x[jt], m.who[jt])
        q = m.score(seen, s, df.iloc[j], m.rows[j]) if len(j) else None
        head_only = {**s, "mix": 1.0}
        out[k]["val"] = summary(r, common) if full else {"right": float(r["right"].mean()), "log_score": float(r["log_score"].mean()),
                                                         "median_km": float(r["km"].median())}
        if q is not None:
            a, b = m.score(seen, head_only, df.iloc[j], m.rows[j]), m.score(ans[k], head_only, df.iloc[i], m.rows[i])
            out[k]["gap"] = {"train_right": round(q["right"].mean(), 3), "val_right": round(r["right"].mean(), 3),
                             "points": round(100 * (q["right"].mean() - r["right"].mean()), 1),
                             "head_alone_points": round(100 * (a["right"].mean() - b["right"].mean()), 1)}
        if full:
            out[k]["baselines"] = baselines(m, m.x[torch.tensor(i, device=DEV)], df.iloc[i], m.rows[i])
        details[f"val_{k}"] = r
        if dev:
            i = pick("dev", k)
            r = m.score(m.answers(m.x[torch.tensor(i, device=DEV)]), s, df.iloc[i], m.rows[i])
            out[k]["dev"], details[f"dev_{k}"] = summary(r, common), r
    out["seconds"] = round(time.time() - t)
    return out, m, details


def prepare(kernel_km: float) -> tuple[Grid, torch.Tensor]:
    grid = Grid.today()
    return grid, kernel_matrix(grid.cells, grid.index, kernel_km).to(DEV)


@hydra.main(version_base=None, config_path="../conf", config_name="everyday")
def main(cfg: DictConfig) -> None:
    folder = RUNS / cfg.name
    folder.mkdir(parents=True, exist_ok=True)
    bank = Bank(cfg.encoders, cfg.layers)
    if bank.missing > 0.001 * bank.found and not cfg.get("partial", False):
        raise SystemExit(f"{bank.missing:,} photos have no features yet; finish embed_photos.py, or say +partial=true for a trial")
    grid, kernel = prepare(cfg.kernel_km)
    tb = SummaryWriter(folder / "tb")
    out, m, details = run(bank, cfg, grid, kernel, tb, dev=bool(cfg.get("dev", False)))
    for k, r in details.items():
        r.to_parquet(folder / f"{k}.parquet", index=False)
    m.save(folder / "model.pt", out["settings"])
    (folder / "result.json").write_text(json.dumps(out, indent=2, default=float) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps(out, indent=2, default=float))
    tb.close()


if __name__ == "__main__":
    main()
