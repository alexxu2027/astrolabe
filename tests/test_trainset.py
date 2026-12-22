import pandas as pd

from astrolabe.driving import LEFT, OSV5M_WRONG, drives_left
from astrolabe.trainset import pick


def labels(n_us=500, n_mt=5):
    rows = [(f"u{i}", "US", f"su{i // 2}") for i in range(n_us)] + [(f"m{i}", "MT", f"sm{i}") for i in range(n_mt)]
    return pd.DataFrame(rows, columns=["id", "country", "sequence"])


def test_driving_side_fixes_the_dataset_errors():
    assert OSV5M_WRONG <= LEFT
    assert all(drives_left(c) for c in ["GB", "IE", "JP", "AU", "TZ", "TH", "ZA"])
    assert not any(drives_left(c) for c in ["US", "FR", "SE", "CN", "MM", "GI", "PH", "RW"])


def test_pick_caps_big_countries_and_keeps_all_of_small_ones():
    got = pick(labels(), cap=200, n_shards=4, seed=0)["country"].value_counts()
    assert got["US"] == 50 and got["MT"] == 5


def test_pick_takes_one_photo_per_drive():
    got = pick(labels(), cap=10_000, n_shards=1, seed=0)
    assert not got["sequence"].duplicated().any()


def test_pick_does_not_depend_on_row_order():
    df = labels()
    a, b = pick(df, 100, 2, 0), pick(df.sample(frac=1, random_state=9), 100, 2, 0)
    assert a["id"].tolist() == b["id"].tolist()


def test_photos_next_to_a_test_photo_are_dropped():
    from astrolabe.datasets import ROOT
    from astrolabe.trainset import drop_near_tests

    t = pd.read_csv(ROOT / "eval" / "sealed_road.csv", nrows=1)
    lat, lon = t["latitude"][0], t["longitude"][0]
    df = pd.DataFrame({"latitude": [lat + 0.005, -89.0], "longitude": [lon, 0.0]})  # 0.005 degrees is about 550 m
    assert drop_near_tests(df)["latitude"].tolist() == [-89.0]
