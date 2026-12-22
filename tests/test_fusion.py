import h3
import numpy as np
import pytest

from astrolabe.fusion import CountryTable, Pool, country_map, explain, fuse, stack
from astrolabe.hexmap import Base, from_points, num_cells

RES = 3


def land_base():
    # A made-up "land": every cell within a few steps of three places.
    cells = set()
    for lat, lon in [(48.8, 2.3), (40.7, -74.0), (-33.9, 151.2)]:
        cells |= set(h3.grid_disk(h3.latlng_to_cell(lat, lon, RES), 6))
    return Base(RES, frozenset(cells), sea_share=0.02)


def two_maps(base):
    a = from_points([48.8, 40.7], [2.3, -74.0], [0.7, 0.3], res=RES, bandwidth_km=100, background=0.1, base=base)
    b = from_points([49.5, -33.9], [3.0, 151.2], [0.5, 0.5], res=RES, bandwidth_km=200, background=0.3, base=base)
    return a, b


def total_mass(m):
    explicit = set(map(str, m.cells))
    bg_left = sum(v * (n - sum(m.base.tier_of(c) == t for c in explicit)) for t, (v, n) in enumerate(m.base.tiers))
    return m.totals.sum() + m.background * bg_left


@pytest.mark.parametrize("base", [None, "land"])
def test_one_source_reproduces_its_map(base):
    base = land_base() if base else Base(RES)
    a, b = two_maps(base)
    f = fuse(stack([a, b]), [1.0, 0.0])
    for lat, lon in [(48.8, 2.3), (-33.9, 151.2), (0.0, -150.0), (40.7, -74.0)]:
        assert f.prob_at(lat, lon) == pytest.approx(a.prob_at(lat, lon), rel=1e-9)
    assert f.rank_of(0.0, -150.0) == pytest.approx(a.rank_of(0.0, -150.0))


@pytest.mark.parametrize("w", [[1.0, 1.0], [0.4, 0.3], [2.0, 0.5]])
def test_fused_map_is_a_distribution(w):
    a, b = two_maps(land_base())
    f = fuse(stack([a, b]), w)
    assert total_mass(f) == pytest.approx(1.0)
    assert np.all(f.probs >= 0)
    # A land cell that no source names still beats a sea cell that no source names.
    far_land = sorted(h3.grid_ring(h3.latlng_to_cell(40.7, -74.0, RES), 6))[0]
    assert far_land not in set(map(str, f.cells))
    assert f.prob_of_cell(far_land) > f.prob_of_cell(h3.latlng_to_cell(0.0, -150.0, RES))


def test_log_pool_formula_and_explanations():
    a, b = two_maps(land_base())
    st = stack([a, b])
    w = np.array([0.8, 1.7])
    f = fuse(st, w)
    c1, c2 = h3.latlng_to_cell(49.0, 2.6, RES), h3.latlng_to_cell(-33.9, 151.2, RES)
    want = w[0] * np.log(a.prob_of_cell(c1) / a.prob_of_cell(c2)) + w[1] * np.log(b.prob_of_cell(c1) / b.prob_of_cell(c2))
    assert np.log(f.prob_of_cell(c1) / f.prob_of_cell(c2)) == pytest.approx(want)
    # Explanations add up to the same difference.
    assert explain(st, w, c1).sum() - explain(st, w, c2).sum() == pytest.approx(want)
    # Source a never named Sydney, so it argues against it.
    assert explain(st, w, c2)[0] < 0 < explain(st, w, c2)[1]


def test_pool_matches_fuse_and_gradient():
    base = land_base()
    rng = np.random.default_rng(0)
    stacks, rows, truth = [], [], []
    for _ in range(6):
        lat, lon = rng.uniform(-40, 50), rng.uniform(-80, 150)
        a = from_points(lat + rng.normal(0, 3, 20), lon + rng.normal(0, 3, 20), np.ones(20), res=RES,
                        bandwidth_km=100, background=0.1, base=base)
        b = from_points(rng.uniform(-40, 50, 20), rng.uniform(-80, 150, 20), np.ones(20), res=RES,
                        bandwidth_km=200, background=0.3, base=base)
        st = stack([a, b])
        stacks.append(st)
        rows.append(st.row_of(h3.latlng_to_cell(lat, lon, RES)))
        truth.append((lat, lon))
    pool = Pool(stacks, rows)
    w = np.array([0.9, 0.4])
    got = pool.log_scores(w)
    want = [np.log(fuse(st, w).prob_at(*t)) for st, t in zip(stacks, truth)]
    assert got == pytest.approx(want)
    f0, g = pool.objective(w)
    eps = 1e-6
    for k in range(2):
        d = np.zeros(2)
        d[k] = eps
        assert (pool.objective(w + d)[0] - f0) / eps == pytest.approx(g[k], rel=1e-3, abs=1e-5)
    # Source a is centred on the truth, b is noise: fitting trusts a more and beats equal weights.
    best = pool.fit()
    assert best[0] > best[1]
    assert pool.objective(best)[0] <= pool.objective(np.array([0.5, 0.5]))[0]


def test_country_map_and_country_probs():
    paris, nyc = h3.latlng_to_cell(48.8, 2.3, RES), h3.latlng_to_cell(40.7, -74.0, RES)
    shared = h3.latlng_to_cell(49.5, 3.0, RES)
    cc = {"FR": {paris, shared}, "US": {nyc}, "BE": {shared}}
    base = Base(RES)
    m = country_map({"FR": 0.6, "US": 0.4, "ZZ": 0.5}, cc, background=0.0, base=base)  # ZZ has no cells: dropped
    assert m.prob_of_cell(nyc) == pytest.approx(0.4)
    assert m.prob_of_cell(paris) == pytest.approx(0.3)
    table = CountryTable(cc)
    assert dict(zip(table.codes, table.size)) == pytest.approx({"BE": 0.5, "FR": 1.5, "US": 1.0})
    probs = dict(zip(table.codes, table.probs(m)))
    assert probs == pytest.approx({"BE": 0.15, "FR": 0.45, "US": 0.4})
    assert table.top(m) == ("FR", pytest.approx(0.45))
    # With a background, each country also gets its share of it.
    m2 = country_map({"US": 1.0}, cc, background=0.5, base=base)
    assert dict(zip(table.codes, table.probs(m2)))["US"] == pytest.approx(0.5 + 0.5 / num_cells(RES))


def test_gate_learns_and_round_trips():
    from astrolabe.fusion import Gate
    rng = np.random.default_rng(1)
    x = rng.normal(size=(400, 8))
    y = (x[:, 0] + 0.3 * rng.normal(size=400) > 0).astype(float)
    g = Gate.fit(x, y, l2=1.0)
    assert np.mean((g.prob(x) > 0.5) == (y == 1)) > 0.85
    g2 = Gate.from_json(g.to_json())
    assert g2.prob(x[:5]) == pytest.approx(g.prob(x[:5]))
    one_d = Gate.fit(x[:, :1], y, l2=1e-3, normalize=False)
    assert one_d.prob(np.array([[3.0]]))[0] > 0.9 > 0.1 > one_d.prob(np.array([[-3.0]]))[0]


def test_switch_with_constant_gate_is_the_one_system():
    from astrolabe.fusion import blend, gated
    a, b = two_maps(land_base())
    st = stack([a, b])
    w_road, w_every = np.array([1.2, 0.1]), np.array([0.2, 0.9])
    lp = gated(st.logp, 0.3)
    assert lp @ np.concatenate([w_road, w_every]) == pytest.approx(st.logp @ blend(np.stack([w_road, w_every]), 0.3))


def test_clue_that_does_not_fire_changes_nothing():
    a, b = two_maps(land_base())
    w = np.array([0.7, 1.3])
    f2 = fuse(stack([a, b]), w)
    st3 = stack([a, None, b])
    f3 = fuse(st3, [w[0], 5.0, w[1]])
    for lat, lon in [(48.8, 2.3), (-33.9, 151.2), (0.0, -150.0)]:
        assert f3.prob_at(lat, lon) == pytest.approx(f2.prob_at(lat, lon))
    assert explain(st3, [w[0], 5.0, w[1]], h3.latlng_to_cell(48.8, 2.3, RES))[1] == 0.0


def test_likelihood_map_ignores_country_size():
    from astrolabe.fusion import likelihood_map
    paris, lyon, nyc = (h3.latlng_to_cell(*ll, RES) for ll in [(48.8, 2.3), (45.7, 4.8), (40.7, -74.0)])
    cc = {"FR": {paris, lyon}, "US": {nyc}}
    m = likelihood_map({"FR": 0.9, "US": 0.3}, cc, background=0.0, base=Base(RES))
    assert m.prob_of_cell(paris) == pytest.approx(m.prob_of_cell(lyon))
    assert m.prob_of_cell(paris) == pytest.approx(3 * m.prob_of_cell(nyc))
    assert m.probs.sum() == pytest.approx(1.0)


def test_fusion_model_file_round_trip(tmp_path):
    import json

    from astrolabe.fusion import FusionModel, Gate
    gate = Gate.fit(np.array([[-1.0], [-0.5], [0.5], [1.0]]), np.array([0, 0, 1, 1.0]), l2=1e-3, normalize=False)
    d = {"sources": ["a", "b"], "settings": {}, "recipes": {"road": [1.0, 0.0], "everyday": [0.0, 2.0]},
         "gate": gate.to_json(), "switch": "zero-shot", "gate_input": {}}
    f = tmp_path / "m.json"
    f.write_text(json.dumps(d))
    m = FusionModel.load(f)
    g = m.road_likeness([2.0])[0]
    assert g > 0.9
    assert m.weights_for(g) == pytest.approx([g, 2 * (1 - g)])
