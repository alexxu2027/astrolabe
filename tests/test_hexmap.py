import h3
import numpy as np
import pytest

from astrolabe.hexmap import from_points, num_cells


def total_mass(m):
    return m.probs.sum() + m.background


def test_mass_sums_to_one():
    m = from_points([40.7, 48.8, -33.9], [-74.0, 2.3, 151.2], [0.5, 0.3, 0.2], res=3,
                    bandwidth_km=100, background=0.05)
    assert total_mass(m) == pytest.approx(1.0)
    assert np.all(np.diff(m.probs) <= 0)  # sorted high to low


def test_single_point_peaks_at_its_own_cell():
    m = from_points([40.7128], [-74.0060], [1.0], res=3, bandwidth_km=50, background=0.0)
    assert str(m.cells[0]) == h3.latlng_to_cell(40.7128, -74.0060, 3)
    assert m.rank_of(40.7128, -74.0060) == 1


def test_tiny_bandwidth_puts_everything_in_one_cell():
    m = from_points([10.0], [20.0], [1.0], res=3, bandwidth_km=0.01, background=0.0)
    assert m.probs[0] == pytest.approx(1.0)


def test_far_away_place_gets_only_background():
    m = from_points([40.7], [-74.0], [1.0], res=3, bandwidth_km=100, background=0.1)
    far = m.prob_at(-33.9, 151.2)  # Sydney
    assert far == pytest.approx(0.1 / num_cells(3))
    assert m.prob_at(40.7, -74.0) > 1000 * far


def test_weights_matter():
    m = from_points([0.0, 50.0], [0.0, 10.0], [0.9, 0.1], res=3, bandwidth_km=50, background=0.0)
    assert m.prob_at(0.0, 0.0) > m.prob_at(50.0, 10.0)
    # Each point's own neighbourhood holds about its weight.
    assert m.top == pytest.approx(h3.cell_to_latlng(h3.latlng_to_cell(0.0, 0.0, 3)))


def test_region_and_contains():
    m = from_points([10.0], [20.0], [1.0], res=3, bandwidth_km=0.01, background=0.2)
    k, frac = m.region(0.5)  # the single explicit cell holds 0.8 + a sliver
    assert k == 1 and frac == 0
    assert m.contains(10.0, 20.0, 0.5) == 1.0
    assert m.contains(-40.0, -60.0, 0.5) == 0.0
    # 90% needs the explicit cell plus half of the 20% background.
    k, frac = m.region(0.9)
    assert frac == pytest.approx(0.5, rel=1e-3)
    assert m.contains(-40.0, -60.0, 0.9) == pytest.approx(0.5, rel=1e-3)


def test_rank_of_background_cell_is_mid_block():
    m = from_points([10.0], [20.0], [1.0], res=3, bandwidth_km=0.01, background=0.2)
    n = len(m.cells)
    assert m.rank_of(-40.0, -60.0) == pytest.approx(n + (num_cells(3) - n + 1) / 2)


def test_dateline():
    m = from_points([0.0], [179.9], [1.0], res=3, bandwidth_km=150, background=0.0)
    assert m.prob_at(0.0, -179.9) > 0.01


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        from_points([], [], [])
    with pytest.raises(ValueError):
        from_points([1.0], [1.0], [0.0])
    with pytest.raises(ValueError):
        from_points([1.0], [1.0], [1.0], background=1.0)


# --- land-aware background (Phase 3b) ---------------------------------------

from astrolabe.hexmap import Base, HexMap  # noqa: E402

NYC = (40.71, -74.0)
LAND = frozenset({h3.latlng_to_cell(*NYC, 3), h3.latlng_to_cell(48.85, 2.35, 3), h3.latlng_to_cell(-33.9, 151.2, 3)})


def test_land_base_mass_and_tiers():
    base = Base(3, LAND, sea_share=0.1)
    (v_land, n_land), (v_sea, n_sea) = base.tiers
    assert n_land == 3 and n_sea == num_cells(3) - 3
    assert v_land * n_land + v_sea * (n_land + n_sea) - (0.1 / num_cells(3)) * n_land == pytest.approx(1.0)
    m = from_points([10.0], [20.0], [1.0], res=3, bandwidth_km=0.01, background=0.3, base=base)
    total = m.totals.sum() + sum(m.bg_of(c) for c in LAND) + (num_cells(3) - 4) * m.bg_of("8001fffffffffff")
    assert total == pytest.approx(1.0)


def test_land_cells_beat_sea_cells():
    base = Base(3, LAND, sea_share=0.02)
    m = from_points([10.0], [20.0], [1.0], res=3, bandwidth_km=0.01, background=0.3, base=base)
    assert m.prob_at(*NYC) > 100 * m.prob_at(0.0, -150.0)  # mid-Pacific
    assert m.prob_at(0.0, -150.0) > 0  # never zero
    assert m.rank_of(*NYC) == pytest.approx(2 + 1)  # explicit cell, then the 3 land cells tie: ranks 2-4, mean 3
    assert m.rank_of(0.0, -150.0) > 4


def test_land_region_takes_land_before_sea():
    base = Base(3, LAND, sea_share=0.02)
    m = from_points([10.0], [20.0], [1.0], res=3, bandwidth_km=0.01, background=0.3, base=base)
    # 0.7 explicit + 0.3 * 0.98 * (3/3) land ~= 0.994: the 0.95 region is the explicit cell plus some land.
    k, frac = m.region(0.95)
    assert 1 < k <= 4 and 0 < frac <= 1
    assert m.contains(*NYC, 0.95) == pytest.approx(frac)
    assert m.contains(0.0, -150.0, 0.95) == 0.0


def _old_region(probs, bg_total, n_total, mass):
    bg = bg_total / n_total
    cum = np.cumsum(probs + bg)
    k = int(np.searchsorted(cum, mass - 1e-12)) + 1
    if k <= len(probs):
        return float(k), 0.0
    extra = min(n_total - len(probs), (mass - cum[-1]) / bg)
    return len(probs) + extra, extra / (n_total - len(probs))


def test_uniform_base_matches_the_phase2_formulas():
    rng = np.random.default_rng(1)
    for _ in range(20):
        n = int(rng.integers(5, 400))
        m = from_points(rng.uniform(-60, 70, n), rng.uniform(-180, 180, n), rng.random(n), res=3,
                        bandwidth_km=float(rng.choice([25, 100, 400])), background=float(rng.choice([0.01, 0.1, 0.5])))
        for mass in (0.5, 0.9, 0.99):
            assert m.region(mass) == pytest.approx(_old_region(m.probs, m.background, num_cells(3), mass))
