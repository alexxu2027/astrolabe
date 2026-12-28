import numpy as np
import pandas as pd
import pytest

from astrolabe import spots
from astrolabe.hexmap import HexMap


def places(*rows):
    return pd.DataFrame([(a, b, n, s) for a, b, n, s in rows], columns=["lat", "lon", "name", "source"])


@pytest.fixture(autouse=True)
def flat(monkeypatch):
    monkeypatch.setattr(spots, "counts", lambda: pd.DataFrame({"place": pd.Series(dtype=float)}))


NOWHERE = HexMap(res=3, cells=np.array([], dtype=str), probs=np.array([]), background=1.0)


def test_two_names_side_by_side_win():
    many = [(10 + k, 20.0, "Burger", "place") for k in range(30)]
    got = spots.find_spots({"Burger": places(*many), "Joe's Books": places((15.001, 20.0, "Joe's Books", "place"),
                                                                          (50, 50, "Joe's Books", "place"))}, NOWHERE)
    assert sorted(got[0].names) == ["Burger", "Joe's Books"]
    assert got[0].lat == pytest.approx(15.0005) and got[0].share > 0.99


def test_part_of_a_name_is_no_second_sign():
    assert spots.different(["CIGAR", "The Decent Cigar Emporium", "Bewley's"]) == ["The Decent Cigar Emporium", "Bewley's"]


def test_one_place_with_both_names_counts_once():
    one = places((10, 20, "Museum of Art", "place"))
    got = spots.find_spots({"Museum of Art": one, "Kunst": one}, NOWHERE)
    assert len(got[0].names) == 1


def test_the_map_decides_between_equal_names():
    import h3
    cell = h3.latlng_to_cell(40.0, -100.0, 3)
    area = HexMap(res=3, cells=np.array([cell]), probs=np.array([0.5]), background=0.5)
    two = places((40.0, -100.0, "Smith's", "place"), (50.0, 10.0, "Smith's", "place"))
    got = spots.find_spots({"Smith's": two}, area)
    assert got[0].lat == 40.0 and len(got) == 2 and sum(s.share for s in got) < 1


def test_towns_are_not_spots():
    assert spots.find_spots({"Perth": places((-32, 116, "Perth", "town"))}, NOWHERE) == []
    assert spots.find_spots({}, NOWHERE) == []
