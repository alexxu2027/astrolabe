import numpy as np
import pytest

from astrolabe.keep import gain, keep


def test_range_covers_photographers_too():
    rng = np.random.default_rng(2)
    who = np.repeat(np.arange(40), 25)
    d = rng.normal(0, 0.2, 40)[who]
    zero, country = np.zeros(1000), rng.integers(0, 200, 1000)
    a, b = gain(zero, d, country, np.arange(1000)), gain(zero, d, country, who)
    assert b["high"] - b["low"] > 2 * (a["high"] - a["low"])


def test_range_widens_with_country_clumps_and_tries():
    rng = np.random.default_rng(0)
    c = np.repeat(np.arange(40), 25)
    clumped = 0.05 + rng.normal(0, 0.2, 40)[c]
    mixed = rng.permutation(clumped)
    zero = np.zeros(len(c))
    a, b, t = gain(zero, clumped, c, c), gain(zero, mixed, c, c), gain(zero, clumped, c, c, tries=5)
    assert a["gain"] == pytest.approx(b["gain"])
    assert a["high"] - a["low"] > 2 * (b["high"] - b["low"])
    assert t["low"] < a["low"] and t["high"] > a["high"]


def test_no_real_gain_rarely_passes():
    rng = np.random.default_rng(1)
    c, zero = np.repeat(np.arange(100), 10), np.zeros(1000)
    passed = 0
    for _ in range(100):
        d = rng.normal(0, 0.2, 100)[c] + rng.normal(0, 0.5, 1000)
        passed += keep(gain(zero, d, c, c), {"low": 0.0})[0]
    assert passed <= 8  # about 2.5 expected


def test_each_condition_can_refuse():
    good, fine = {"gain": 0.05, "low": 0.02, "high": 0.08}, {"low": -0.005}
    assert keep(good, fine) == (True, [])
    assert not keep({**good, "gain": 0.015, "low": 0.01}, fine)[0]
    assert not keep({**good, "low": -0.01}, fine)[0]
    assert not keep(good, {"low": -0.02})[0]
    with pytest.raises(ValueError):
        gain([0.0], [np.inf], ["FR"], ["ann"])
