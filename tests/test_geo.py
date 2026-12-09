import numpy as np
import pytest

from astrolabe.geo import geoscore, haversine_km, summarize
from astrolabe.priors.base import PriorOutput


def test_haversine_known_distances():
    # New York (JFK) to London (LHR) is about 5,540 km.
    assert haversine_km(40.6413, -73.7781, 51.4700, -0.4543) == pytest.approx(5540, rel=0.01)
    assert haversine_km(10, 20, 10, 20) == pytest.approx(0)
    # A quarter of the way around the equator.
    assert haversine_km(0, 0, 0, 90) == pytest.approx(10007.5, rel=0.001)


def test_haversine_handles_dateline_and_poles():
    assert haversine_km(0, 179.5, 0, -179.5) == pytest.approx(111.2, rel=0.01)
    assert haversine_km(90, 0, 90, 123) == pytest.approx(0, abs=1e-6)


def test_haversine_broadcasts():
    d = haversine_km([0, 0], [0, 0], [0, 0], [1, 2])
    assert d.shape == (2,)
    assert d[1] == pytest.approx(2 * d[0])


def test_geoscore_endpoints():
    assert geoscore(0) == pytest.approx(5000)
    assert geoscore(1492.7) == pytest.approx(5000 / np.e)


def test_summarize_thresholds_are_inclusive():
    s = summarize([0.5, 1.0, 30, 800, 3000])
    assert s["n"] == 5
    assert s["within_1km"] == pytest.approx(0.4)
    assert s["within_25km"] == pytest.approx(0.4)
    assert s["within_200km"] == pytest.approx(0.6)
    assert s["within_750km"] == pytest.approx(0.6)
    assert s["within_2500km"] == pytest.approx(0.8)
    assert s["median_km"] == pytest.approx(30)


def test_summarize_rejects_empty():
    with pytest.raises(ValueError):
        summarize([])


def test_prior_output_top_and_validation():
    out = PriorOutput(lats=np.array([1.0, 2.0]), lons=np.array([3.0, 4.0]), weights=np.array([0.2, 0.7]))
    assert out.top == (2.0, 4.0)
    with pytest.raises(ValueError):
        PriorOutput(lats=np.array([1.0]), lons=np.array([1.0, 2.0]), weights=np.array([1.0]))
