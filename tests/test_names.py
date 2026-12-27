import h3
import numpy as np
import pandas as pd
import pytest

from astrolabe import names
from astrolabe.hexmap import Base


def test_a_name_counts_only_if_the_second_reading_finds_it():
    first = "business: Hotel Brückner\nplace: Bangkok\nlogo: none\nother: EXIT\nbusiness: 文の里商店街\nstreet: Main St"
    second = ["HOTEL\nEXIT", "Bruckner", "文の里商店街 入口", "Main St"]
    assert names.kept(first, second) == [("business", "Hotel Brückner"), ("business", "文の里商店街")]


def test_small_reading_mistakes_are_forgiven_only_in_long_words():
    assert names.found_again("Palfinger", ["Palfingen"])
    assert not names.found_again("Next", ["Neat"])
    assert not names.found_again("Hotel Astoria", ["Hotel"])
    assert not names.found_again("...", ["..."])


def test_items_drops_empty_and_repeated_lines():
    assert names.items("business: Cafe\nlogo: CAFÉ\nother: 42\nplace:\nnonsense") == [("business", "Cafe")]


def test_which_places_a_name_may_stand_for():
    def rows(*how):
        return pd.DataFrame({"how": how})
    found = {"Pizzas": rows("exact"), "Palfinger": rows("exact", "starts"), "Tolga Hotel": rows("starts"), "赤塚": rows("starts"),
             "Restoran Lou Wong": rows("starts"), "KFC": rows(*["exact"] * 301)}
    assert names.places_of("Pizzas", found) is None and names.places_of("KFC", found) is None
    assert len(names.places_of("Palfinger", found)) == 1
    assert len(names.places_of("Tolga Hotel", found)) == 1 and len(names.places_of("赤塚", found)) == 1
    assert len(names.places_of("Restoran Lou Wong Tauge Ayam", found)) == 1
    assert len(names.places_of("Nowhere Inn", found)) == 0


@pytest.fixture
def few_places(monkeypatch):
    here, there = (h3.latlng_to_cell(a, b, 3) for a, b in ((48.85, 2.35), (-33.9, 151.2)))
    monkeypatch.setattr(names, "counts", lambda: pd.DataFrame({"place": [1000, 100]}, index=[here, there]))
    return here, there


def test_commonness_is_a_share_of_the_places_there(few_places):
    here, there = few_places
    at = pd.DataFrame({"lat": [48.85, 48.85, -33.9], "lon": [2.35, 2.35, 151.2]})
    got = names.commonness(at, few=0)
    assert got == pytest.approx({here: 0.002, there: 0.01})
    near = names.commonness(at, few=0, near=0.5)
    assert sum(near.values()) == pytest.approx(0.012) and near[there] == pytest.approx(0.005) and len(near) == 14


def test_the_map_sums_to_one_and_two_names_point_to_where_they_agree(few_places):
    here, there = few_places
    base = Base(3)
    one = names.clue_map([{here: 1.0, there: 1.0}], 0.3, base)
    assert one.probs.sum() + one.background == pytest.approx(1) and one.background == pytest.approx(0.3)
    two = names.clue_map([{here: 1.0, there: 1.0}, {here: 1.0}], 0.3, base)
    assert two.probs.sum() + two.background == pytest.approx(1)
    assert two.cells[0] == here and two.prob_of_cell(here) > 0.99
    assert names.clue_map([{}, {}], 0.3, base) is None
    assert np.all(one.probs >= 0)


def test_a_name_found_everywhere_says_nothing():
    base = Base(3)
    cells = [c for r in h3.get_res0_cells() for c in h3.cell_to_children(r, 3)]
    m = names.clue_map([dict.fromkeys(cells, 0.01)], 0.3, base)
    assert m.totals.max() / m.totals.min() == pytest.approx(1)


def test_only_a_place_s_own_sign_counts():
    chances = dict.fromkeys("ABCDEFGH", 0.0) | {"A": 0.2, "B": 0.1, "C": 0.1, "F": 0.4}
    assert names.sorted_as_place(chances, 0.5) and not names.sorted_as_place(chances, 0.6)


def test_a_state_is_its_hexagons_not_one_point(monkeypatch):
    who = pd.DataFrame({"key": ["colorado", "la rioja", "la rioja"], "country": ["US", "ES", "AR"], "part": ["CO", "27", "12"]})
    where = pd.DataFrame({"country": ["US", "US", "ES", "AR"], "part": ["CO", "CO", "27", "12"], "cell": list("abcd")})
    monkeypatch.setattr(names, "_regions", lambda: (who, where))
    assert names.region("COLORADO") == {"a": 0.5, "b": 0.5}
    assert names.region("La Rioja") == {"c": 1.0, "d": 1.0}
    assert names.region("Cafe") == {} and names.region("CO") == {}


def test_writing_without_spaces():
    assert names.unspaced("赤塚") and names.unspaced("文の里商店街")
    assert not names.unspaced("Mito") and not names.unspaced("KFC 赤塚") and not names.unspaced("塚")


@pytest.mark.skipif(not (names.LIST / "names.parquet").exists(), reason="the name list is only on the main PC")
def test_lookup_finds_names_written_differently():
    d = names.lookup(["McDONALD’S", "old woman bay", "é"])
    assert set(d["asked"]) >= {"McDONALD’S", "old woman bay"} and (d["asked"] == "McDONALD’S").sum() > 30_000
    assert (d[(d["asked"] == "old woman bay") & (d["how"] == "exact")]["country"] == "CA").all()


@pytest.mark.skipif(not (names.LIST / "names.parquet").exists(), reason="the name list is only on the main PC")
def test_a_station_sign_finds_the_station():
    d = names.lookup(["赤塚"])
    assert "赤塚駅" in set(d["name"]) and d["name"].str.len().max() <= 5
