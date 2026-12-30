import pandas as pd

from astrolabe.road import FOLDS, choose, fold_of


def photos(rows):
    return pd.DataFrame(rows, columns=["id", "who", "split", "latitude", "longitude"])


def test_photos_near_a_held_out_photo_are_left_out():
    held = photos([("v", "vera", "val", 10.0, 20.0)])
    everything = photos([("v", "vera", "val", 10.0, 20.0), ("v2", "vera", "val", 50.0, 20.0),
                         ("near", "tom", "train", 10.005, 20.0), ("far", "tom", "train", 10.02, 20.0)])
    assert choose(everything, held)["id"].tolist() == ["far", "v"]  # v2 isn't one of the photos that are scored


def test_folds_are_fixed_and_all_used():
    f = [fold_of(f"person {i}") for i in range(500)]
    assert f == [fold_of(f"person {i}") for i in range(500)]
    assert set(f) == set(range(FOLDS)) and min(f.count(k) for k in range(FOLDS)) > 60
