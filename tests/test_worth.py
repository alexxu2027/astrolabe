import numpy as np
import pytest

from astrolabe import worth as W
from astrolabe.hexmap import from_points

RNG = np.random.default_rng(1)


def world(n=60):
    lat, lon = RNG.uniform(-50, 60, n), RNG.uniform(-170, 170, n)
    at = lambda a, b: from_points([a], [b], [1.0], bandwidth_km=100, background=0.5)
    now = [at(np.clip(a + RNG.normal(0, 3), -80, 80), b) for a, b in zip(lat, lon)]
    return lat, lon, now, at, np.array([f"p{i % 20}" for i in range(n)])


def test_a_source_that_knows_helps_and_noise_does_not():
    lat, lon, now, at, who = world()
    a, b, _ = W.compare(now, [at(x, y) for x, y in zip(lat, lon)], lat, lon, who)
    assert (b - a).mean() > 0.5
    a, b, _ = W.compare(now, [at(x, y) for x, y in zip(RNG.permutation(lat), RNG.permutation(lon))], lat, lon, who)
    assert (b - a).mean() < 0.05


def test_silent_source_changes_nothing():
    lat, lon, now, _, who = world(30)
    a, b, _ = W.compare(now, [None] * 30, lat, lon, who)
    assert np.allclose(a, b, atol=1e-6)


def test_photos_outside_the_tune_half_are_refused(monkeypatch):
    monkeypatch.setattr(W, "load", lambda ds: {"ids": ["a", "b"]})
    with pytest.raises(ValueError):
        W.worth({"im2gps3k": {"a": None, "b": None, "test-photo": None}})


def test_bar():
    g = lambda gain, low: {"gain": gain, "low": low}
    assert W.verdict(g(0.05, 0.01), g(0, -0.005))
    assert not W.verdict(g(0.03, 0.01), g(0, 0))
    assert not W.verdict(g(0.05, -0.01), g(0, 0))
    assert not W.verdict(g(0.05, 0.01), g(0, -0.02))
