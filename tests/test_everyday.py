import h3
import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf

from astrolabe import everyday as E
from astrolabe.datasets import ROOT
from astrolabe.hexmap import Base, from_points

CELLS, INDEX = E.cell_index()


@pytest.fixture(scope="module")
def grid():
    land = [c for c in CELLS if h3.cell_to_latlng(c)[0] > 0]
    west = {c for c in land if h3.cell_to_latlng(c)[1] < 0}
    return E.Grid.make(Base(3, frozenset(land)), {"AA": west, "BB": set(land) - west})


def test_a_photographer_is_always_in_the_same_part():
    parts = [E.split_of(f"u{i}") for i in range(4000)]
    assert parts == [E.split_of(f"u{i}") for i in range(4000)]
    assert 0.03 < parts.count("val") / 4000 < 0.07 and 0.03 < parts.count("dev") / 4000 < 0.07


def test_cells_are_small_where_photos_are_many_and_no_photo_is_lost():
    rng = np.random.default_rng(0)
    lat = np.r_[rng.normal(48, 2, 3000), rng.uniform(-60, 70, 300)]
    lon = np.r_[rng.normal(2, 3, 3000), rng.uniform(-180, 180, 300)]
    rows = E.rows_of(lat, lon, INDEX)
    c = E.adaptive_cells(rows, CELLS, most=200, least=20)
    n = np.bincount(c[rows])
    assert (c[rows] >= 0).all() and len(n) == c.max() + 1 and (n > 0).all()
    size = np.bincount(c[c >= 0])
    assert size[c[INDEX[h3.latlng_to_cell(48, 2, 3)]]] < 60 < np.median(size[n < 60])
    many = np.bincount(rows, minlength=len(CELLS))
    for k in np.flatnonzero(n > 200):  # only a single hexagon, or joined leftovers, may hold more than `most`
        assert many[c == k].max() > 200 or many[c == k].max() < 20


def test_spread_and_kernel_share_out_everything(grid):
    rows = E.rows_of([48.0, 48.0, 51.0], [2.0, 2.0, 0.1], INDEX)
    c = E.adaptive_cells(rows, CELLS, most=100, least=1)
    s = E.spread_matrix(c, rows, grid.values, 0.5).to_dense()
    assert s.sum(1).numpy() == pytest.approx(np.ones(len(s)), abs=1e-4)
    assert s[c[rows[0]], rows[0]] > s[c[rows[2]], rows[2]] > 0
    k = E.kernel_matrix(CELLS, INDEX, 60)
    assert torch.sparse.sum(k, 1).to_dense().numpy() == pytest.approx(np.ones(len(CELLS)), abs=1e-4)
    row = k[int(rows[0])].to_dense()
    assert row.argmax() == rows[0] and (row > 0).sum() > 6


def test_soft_targets_fall_with_distance():
    t = E.soft_targets(np.array([[48.0, 2.0], [51.0, 0.0], [-33.0, 151.0]]), 100)
    assert t[0, 0] > t[0, 1] > t[0, 2] and t.sum(1).numpy() == pytest.approx(np.ones(3))
    assert torch.equal(E.soft_targets(np.zeros((3, 2)), 0), torch.eye(3))


def test_neighbours_can_leave_out_the_photographers_own_photos():
    g = torch.nn.functional.normalize(torch.tensor([[1.0, 0], [0.9, 0.1], [0, 1]]), dim=1)
    q = torch.tensor([[1.0, 0]])
    assert E.neighbours(q, g, 1)[1].item() == 0
    assert E.neighbours(q, g, 1, (torch.tensor([7]), torch.tensor([7, 8, 9])))[1].item() == 1


def test_a_map_gives_the_same_probability_as_the_full_row(grid):
    p = np.zeros(len(CELLS))
    p[[INDEX[h3.latlng_to_cell(a, b, 3)] for a, b in ((48, 2), (51, 0), (40, -75))]] = [0.6, 0.3, 0.1]
    m = E.to_hexmap(p, 0.05, grid, share=1.0)
    full = 0.95 * p + 0.05 * grid.values
    assert m.prob_at(48, 2) == pytest.approx(full[INDEX[h3.latlng_to_cell(48, 2, 3)]], rel=1e-6)
    assert m.prob_at(-20, 30) == pytest.approx(full[INDEX[h3.latlng_to_cell(-20, 30, 3)]], rel=1e-6)
    assert m.probs.sum() + m.background == pytest.approx(1)
    cut = E.to_hexmap(p, 0.05, grid, share=0.85)
    assert len(cut.cells) == 2 and cut.probs.sum() + cut.background == pytest.approx(1)


def test_scores_agree_with_the_projects_own_maps(grid):
    m = from_points([48.0, 47.0], [2.0, 8.0], [2, 1], bandwidth_km=100, background=0.05, base=grid.base)
    p = m.background * grid.values
    p[[INDEX[str(c)] for c in m.cells]] += m.probs
    r = E.score_maps(torch.tensor(p[None], dtype=torch.float32), torch.tensor([INDEX[h3.latlng_to_cell(48, 2, 3)]]), [48.0], [2.0], grid)
    assert r["log_score"][0] == pytest.approx(np.log(m.prob_at(48, 2)), abs=1e-4)
    assert r["country_guess"][0] == "BB" and r["km"][0] < 100


def test_the_whole_pipeline_learns_and_is_scored_on_new_photographers(grid, monkeypatch, tmp_path):
    import sys

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import train_everyday as T

    monkeypatch.setattr(T, "DEV", "cpu")
    rng = np.random.default_rng(0)
    towns = np.array([[48, 2], [40, -75], [35, 139], [60, 25]], float)
    n, k = 3000, rng.integers(0, 4, 3000)
    who = np.array([f"p{i}" for i in rng.integers(0, 400, n)])
    spot = towns[k] + rng.normal(0, 0.3, (n, 2))
    df = pd.DataFrame({"id": [f"i{i}" for i in range(n)], "latitude": spot[:, 0], "longitude": spot[:, 1], "who": who, "year": 2010,
                       "country": np.where(spot[:, 1] < 0, "AA", "BB"), "kind": "road", "split": [E.split_of(w) for w in who]})
    bank = T.Bank.__new__(T.Bank)
    bank.df, bank.layers = df, [0]
    bank.x = {"a": torch.tensor(np.eye(4)[k][:, None] @ rng.normal(size=(4, 16)) + rng.normal(0, 0.2, (n, 1, 16))).half()}
    cfg = OmegaConf.merge(OmegaConf.load(ROOT / "conf" / "everyday.yaml"),
                          {"encoders": ["a"], "layers": [0], "batch": 128, "epochs": 8, "hidden": 32, "k": 20, "whiten": 8,
                           "target": "road", "most": 200, "least": 10, "ema": 0.9})
    out, m, details = T.run(bank, cfg, grid, E.kernel_matrix(CELLS, INDEX, 60))
    assert out["road"]["val"]["right"][0] > 0.95 > out["road"]["baselines"]["places_only"]["right"]
    assert not set(details["val_road"]["who"]) & set(df["who"].iloc[m.train])
    assert abs(out["road"]["gap"]["points"]) < 5
    # tune() scores photos the same way as the full maps do
    assert details["val_road"]["log_score"].mean() == pytest.approx(out["road"]["tuned_on_itself"]["log_score"], abs=1e-3)
    m.save(tmp_path / "m.pt", out["settings"])
    monkeypatch.setattr(T, "prepare", lambda km: (grid, E.kernel_matrix(CELLS, INDEX, km)))
    again, settings = T.Maps.load(tmp_path / "m.pt")
    x = m.x[:5]
    assert torch.allclose(again.full(again.answers(x), settings), m.full(m.answers(x), out["settings"]), atol=1e-6)
    sys.modules.pop("train_everyday")


def test_corrections_start_at_nothing_and_merge_without_changing_answers():
    import timm

    torch.manual_seed(0)
    net = timm.create_model("vit_tiny_patch16_224", num_classes=0, depth=3, img_size=32).eval()
    x = torch.randn(2, 3, 32, 32)
    before = net(x)
    new = E.add_lora(net, 2, rank=4, scale=1.0)
    assert len(new) == 2 * 2 * 4 and torch.allclose(net(x), before, atol=1e-5)  # two blocks, four layers each
    net(x).sum().backward()
    assert all(p.grad is None for n, p in net.named_parameters() if not n.endswith((".up", ".down")))
    for p in new:
        p.data += 0.05 * torch.randn_like(p)
    tuned = net(x)
    assert len(E.lora_state(net)) == 16 and not torch.allclose(tuned, before, atol=1e-3)
    E.merge_lora(net, 2)
    assert not any(isinstance(m, E.LoRA) for m in net.modules()) and torch.allclose(net(x), tuned, atol=1e-4)
