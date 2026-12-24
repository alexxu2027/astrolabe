import numpy as np
import pytest
from PIL import Image

from astrolabe.borders import COUNTRIES
from astrolabe.vlm import OTHER_NAMES, Tree, answer_map, country_probs, fit_inside, names, parse_place

needs_borders = pytest.mark.skipif(not COUNTRIES.exists(), reason="run scripts/build_borders.py first")


def test_tree_only_asks_where_names_split():
    # tokens: 1 2 9 | 1 3 9 | 4 5 9 ; the model is run at the start and after "1"
    t = Tree([[1, 2, 9], [1, 3, 9], [4, 5, 9]])
    assert t.splits == [(), (1,)]
    logp = np.log(np.full((2, 10), 0.01))
    logp[0, 1], logp[0, 4] = np.log(0.6), np.log(0.4)
    logp[1, 2], logp[1, 3] = np.log(0.75), np.log(0.25)
    assert np.allclose(np.exp(t.score(logp)), [0.45, 0.15, 0.4])


def test_a_name_that_starts_another_is_told_apart_by_its_end():
    t = Tree([[7, 9], [7, 8, 9]])  # "Guinea", "Guinea-Bissau"; 9 is the end mark
    assert t.splits == [(), (7,)]
    logp = np.full((2, 10), -50.0)
    logp[0, 7], logp[1, 9], logp[1, 8] = 0.0, np.log(0.9), np.log(0.1)
    assert np.allclose(np.exp(t.score(logp)), [0.9, 0.1])


def test_same_tokens_twice_is_an_error():
    with pytest.raises(ValueError):
        Tree([[1, 9], [1, 9]])


@needs_borders
def test_no_name_belongs_to_two_countries():
    from astrolabe.borders import Borders
    codes = sorted(Borders().cells(3))
    every = [n for ns in names(codes).values() for n in ns]
    assert len(every) == len(set(every))
    assert set(OTHER_NAMES) <= set(codes)


@pytest.mark.parametrize("text, want", [
    ("Paris, France (48.8566, 2.3522)", ("Paris, France", 48.8566, 2.3522)),
    ("Lima, Peru (-12.05, -77.04)\nIgnore this", ("Lima, Peru", -12.05, -77.04)),
    ("Lima, Peru (12.05° S, 77.04° W)", ("Lima, Peru", -12.05, -77.04)),
    ("somewhere (99.0, 10.0)", None),
    ("null (0, 0)", None),
    ("I can't tell.", None),
])
def test_parse_place(text, want):
    assert parse_place(text) == want


def test_photos_are_only_ever_shrunk():
    assert fit_inside(Image.new("RGB", (4000, 2000)), 768**2).size == (1086, 543)
    assert fit_inside(Image.new("L", (300, 200)), 768**2).size == (300, 200)


def test_taking_away_the_blank_answer():
    logp, blank = np.log([0.5, 0.5]), np.log([0.8, 0.2])
    assert np.allclose(country_probs(logp), [0.5, 0.5])
    assert np.allclose(country_probs(logp, blank, minus_blank=1.0), [0.2, 0.8])


@needs_borders
def test_answer_map_adds_up_and_follows_the_places_drawn():
    from astrolabe.borders import Borders
    from astrolabe.hexmap import Base
    cells = Borders().cells(3)
    base = Base(3, frozenset().union(*cells.values()))
    drawn = ["Paris, France (48.86, 2.35)", "no idea"]
    m = answer_map({"FR": 0.9, "ES": 0.1}, drawn, cells, base, background=0.1, place_share=0.6)
    assert np.isclose(m.probs.sum() + m.background, 1.0)
    flat = answer_map({"FR": 0.9, "ES": 0.1}, [], cells, base, background=0.1, place_share=0.6)
    assert np.isclose(flat.probs.sum() + flat.background, 1.0)
    assert m.prob_at(48.86, 2.35) > 2 * flat.prob_at(48.86, 2.35)
    assert m.prob_at(40.4, -3.7) < flat.prob_at(40.4, -3.7)
