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


def test_everyday_words_need_a_full_match():
    found = pd.DataFrame({"asked": ["Cafe", "Cafe", "Palfinger"], "how": ["exact", "starts", "starts"]})
    assert len(names.matches("Cafe", found, True)) == 1
    assert len(names.matches("Palfinger", found, True)) == 1
    assert len(names.matches("Palfinger", found, False)) == 0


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


@pytest.mark.skipif(not (names.LIST / "names.parquet").exists(), reason="the name list is only on the main PC")
def test_lookup_finds_names_written_differently():
    d = names.lookup(["McDONALD’S", "old woman bay", "é"])
    assert set(d["asked"]) >= {"McDONALD’S", "old woman bay"} and (d["asked"] == "McDONALD’S").sum() > 30_000
    assert (d[(d["asked"] == "old woman bay") & (d["how"] == "exact")]["country"] == "CA").all()
