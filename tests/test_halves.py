import numpy as np
import pandas as pd
import pytest

from astrolabe.datasets import DATASETS
from astrolabe.halves import photographers, tune_mask


def test_no_photographer_is_in_both_halves_and_order_does_not_matter():
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"id": range(500), "creator_username": rng.zipf(1.6, 500).clip(max=60).astype(str)})
    t = tune_mask(df)
    assert not set(df[t].creator_username) & set(df[~t].creator_username)
    mixed = df.sample(frac=1, random_state=1)
    assert (tune_mask(mixed) == t[mixed.index]).all()


def test_photographer_comes_from_the_file_name_when_there_is_no_column():
    df = pd.DataFrame({"path": ["1_a_2_33@N00.jpg", "2_b_2_44@N01.jpg"]})
    assert photographers(df).tolist() == ["33@N00", "44@N01"]
    with pytest.raises(ValueError):
        photographers(pd.DataFrame({"path": ["holiday.jpg"]}))


@pytest.mark.parametrize("name", DATASETS)
def test_real_sets_split_evenly(name):
    if not DATASETS[name].sample.exists():
        pytest.skip("this set is kept locally")
    df = pd.read_csv(DATASETS[name].sample, dtype={"id": str}, keep_default_na=False)
    t, who = tune_mask(df), photographers(df)
    assert not set(who[t]) & set(who[~t])
    assert abs(t.mean() - 0.5) < 0.01
