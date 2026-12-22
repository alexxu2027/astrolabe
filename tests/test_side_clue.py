import subprocess
import sys

import h3
import numpy as np
import pytest

from astrolabe.calibrate import calibration_gap, fit_temperature, reliability, sigmoid, threshold_for
from astrolabe.fusion import CountryTable, explain, fuse, stack
from astrolabe.hexmap import Base
from astrolabe.sources import side_clue, text_map
from astrolabe.why import explain_photo

CELLS = {"GB": {h3.latlng_to_cell(52, -1, 3)}, "FR": {h3.latlng_to_cell(47, 2, 3)}, "AQ": {h3.latlng_to_cell(-80, 0, 3)}}
BASE = Base(3, frozenset().union(*CELLS.values()))


def side(logit, t=1.0):
    c = side_clue(logit, t, CELLS)
    return c, text_map("drive_side", c, 0.05, BASE, CELLS)


def test_clue_favours_countries_on_the_seen_side():
    _, left = side(2.0)
    _, right = side(-2.0)
    p = lambda m, c: m.prob_of_cell(next(iter(CELLS[c])))
    assert p(left, "GB") > p(left, "AQ") > p(left, "FR")
    assert p(right, "GB") == pytest.approx(p(left, "FR"))
    _, none = side(0.0)
    assert p(none, "GB") == pytest.approx(p(none, "FR"))
    assert side_clue(2.0, 4.0, CELLS)["p_left"] < side_clue(2.0, 1.0, CELLS)["p_left"]


def test_clue_tips_an_undecided_map_and_says_so():
    from astrolabe.fusion import country_map

    sources = ["streetclip", "drive_side"]
    clue, m = side(3.0)
    st = stack([country_map({"FR": 0.5, "GB": 0.5}, CELLS, 0.05, BASE), m])
    table, w = CountryTable(CELLS), np.array([1.0, 1.0])
    assert table.top(fuse(st, w))[0] == "GB"
    push = explain(st, w, next(iter(CELLS["GB"])))
    assert push[1] > 0
    out = explain_photo(st, w, table, 0.9, sources, {"drive_side": clue})
    assert "Traffic seems to drive on the left (95% sure)." in out["line"]
    unsure, m0 = side(0.2)
    st = stack([country_map({"FR": 0.5, "GB": 0.5}, CELLS, 0.05, BASE), m0])
    assert "Traffic" not in explain_photo(st, w, table, 0.9, sources, {"drive_side": unsure})["line"]


def test_the_clue_is_off_unless_enabled():
    code = ("from astrolabe import sources as s; a = list(s.SOURCES); s.enable('drive_side'); s.enable('drive_side'); "
            "assert 'drive_side' not in a and s.SOURCES == a + ['drive_side'] and s.TRAINED_SOURCES == ['drive_side']")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_temperature_is_recovered():
    rng = np.random.default_rng(0)
    true = rng.normal(0, 1.5, 40_000)
    y = rng.random(len(true)) < sigmoid(true)
    assert fit_temperature(true * 3, y) == pytest.approx(3, rel=0.05)


def test_confidence_bars():
    rng = np.random.default_rng(1)
    conf = rng.random(20_000)
    ok = rng.random(len(conf)) < conf
    assert calibration_gap(conf, ok) < 0.02 < calibration_gap(np.sqrt(conf), ok)
    assert sum(b["photos"] for b in reliability(conf, ok)) == len(conf)
    assert threshold_for(conf, ok, 0.8) == pytest.approx(0.6, abs=0.05)  # above 0.6 the average is 0.8
    assert threshold_for(conf, np.zeros(len(conf), bool), 0.5) is None
    assert threshold_for([0.9] * 10, [True] * 10, 0.5) is None  # too few photos
