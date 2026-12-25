import subprocess
import sys

import h3
import numpy as np
import pytest

from astrolabe.calibrate import calibration_gap, corrected, fit_confidence, fit_temperature, reliability, sigmoid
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
    everyday = explain_photo(st, w, table, 0.1, sources, {"drive_side": clue})
    assert "Traffic" not in everyday["line"]  # the model is close to guessing on everyday photos
    fixed = explain_photo(st, w, table, 0.9, sources, None, {"intercept": 0.0, "confidence": 1.0, "road_like": -9.0})
    assert fixed["conf"] < 0.1 and fixed["word"] == "unsure" and fixed["country"] == out["country"]
    unsure, m0 = side(0.2)
    st = stack([country_map({"FR": 0.5, "GB": 0.5}, CELLS, 0.05, BASE), m0])
    assert "Traffic" not in explain_photo(st, w, table, 0.9, sources, {"drive_side": unsure})["line"]


def test_the_clue_is_on_and_can_be_left_out():
    code = ("from astrolabe import sources as s; a = list(s.SOURCES); s.use_trained([]); b = list(s.SOURCES); "
            "s.use_trained(['drive_side', 'everyday']); assert a == b + ['drive_side', 'everyday'] == s.SOURCES and 'drive_side' not in b")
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


def test_confidence_curve_fixes_an_overconfident_map():
    rng = np.random.default_rng(1)
    true, road = rng.normal(0, 1.5, 20_000), rng.integers(0, 2, 20_000)
    ok = rng.random(len(true)) < sigmoid(true)
    said = sigmoid(2 * true + road)  # too sure, and more so on road photos
    fixed = corrected(said, road, fit_confidence(said, road, ok))
    assert calibration_gap(fixed, ok) < 0.02 < calibration_gap(said, ok)
    assert calibration_gap(fixed[road == 1], ok[road == 1]) < 0.03
    with pytest.raises(ValueError):
        fit_confidence(said, road, ~ok)


def test_merging_equal_rows_changes_no_score():
    from astrolabe.fusion import Pool, Stack, compact, country_map

    maps = [country_map({"FR": 0.7, "GB": 0.3}, CELLS, 0.05, BASE), side(2.0)[1]]
    st = stack(maps)
    a, b, rows = [], [], []
    for cell in [*CELLS["GB"], *CELLS["AQ"], h3.latlng_to_cell(0, -140, 3)]:
        r = st.row_of(cell)
        lp, n, r2 = compact(st.logp, st.counts, r)
        a.append(st)
        b.append(Stack(cells=None, tiers=None, logp=lp, counts=n, base=BASE))
        rows.append((r, r2))
        assert n.sum() == st.counts.sum() and (lp[r2] == st.logp[r]).all()
    w = [0.8, 0.6]
    before, after = Pool(a, [r for r, _ in rows]), Pool(b, [r for _, r in rows])
    np.testing.assert_allclose(after.log_scores(w), before.log_scores(w))
    np.testing.assert_allclose(after.objective(np.array(w))[1], before.objective(np.array(w))[1])


def test_saved_recipe_matches_the_sources_in_use():
    import json

    from astrolabe.sources import ROOT, SOURCES

    model = json.loads((ROOT / "results" / "fusion_model.json").read_text(encoding="utf-8"))
    assert model["sources"] == SOURCES and len(model["recipes"]["road"]) == len(SOURCES)


def test_a_finished_map_goes_into_the_fusion_unchanged():
    cells = np.array([next(iter(CELLS["FR"])), next(iter(CELLS["GB"]))])
    m = text_map("everyday", {"cells": cells, "probs": np.array([0.7, 0.2]), "background": 0.1}, "its own", BASE, CELLS)
    assert m.prob_of_cell(cells[0]) == pytest.approx(0.7 + 0.1 * BASE.values(cells[:1])[0])
    assert m.base is BASE and stack([m, None]).logp.shape[1] == 2
