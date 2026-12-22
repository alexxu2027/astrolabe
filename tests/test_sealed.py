import pandas as pd
import pytest

from astrolabe.datasets import DATASETS, SEALED, get
from astrolabe.sealed import fingerprint, is_open, is_phone, pick_road


def test_sealed_sets_stay_shut(monkeypatch):
    monkeypatch.delenv("ASTROLABE_OPEN_SEALED", raising=False)
    assert not set(SEALED) & set(DATASETS)
    for name in SEALED:
        with pytest.raises(PermissionError):
            get(name)
        assert get(name, scoring=False).name == name
    monkeypatch.setenv("ASTROLABE_OPEN_SEALED", "1")
    assert get("sealed_road").tag == "_sealed_road"


def test_pick_road_shares_nothing_with_the_used_sample():
    df = pd.DataFrame({"id": [str(i) for i in range(12)], "sequence": ["a", "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k"],
                       "latitude": [float(i) for i in range(12)], "longitude": 0.0, "country": ["FR"] * 8 + ["NA"] * 4})
    used = pd.DataFrame({"id": ["2"], "sequence": ["b"], "latitude": [5.001], "longitude": [0.0]})
    out = pick_road(df, used, cap=3, seed=1)
    assert "b" not in set(out["sequence"]) and "5" not in set(out["id"])  # same drive; 100 m away
    assert out["sequence"].is_unique and out["country"].value_counts().max() == 3
    assert out.equals(pick_road(df.sample(frac=1, random_state=9), used, cap=3, seed=1))


def test_phone_and_licence_rules():
    assert is_phone("Apple") and is_phone("samsung") and not is_phone("DJI") and not is_phone("Canon")
    assert is_open("CC BY-SA 4.0") and is_open("CC0") and is_open("CC BY 2.0")
    assert not is_open("CC BY-NC 4.0") and not is_open("CC BY-ND 2.0") and not is_open("")


def test_fingerprint_ignores_line_endings(tmp_path):
    (tmp_path / "a").write_bytes(b"x\r\ny\r\n")
    (tmp_path / "b").write_bytes(b"x\ny\n")
    assert fingerprint(tmp_path / "a") == fingerprint(tmp_path / "b")


def test_pick_everyday_spreads_over_photographers():
    from astrolabe.sealed import pick_everyday
    df = pd.DataFrame([{"id": f"{c}{u}{i}", "user": u, "country": c, "latitude": k * 10 + i, "longitude": 0.0}
                       for k, c in enumerate("ABCDE") for u in ("ann", "bo", "cy") for i in range(5)])
    out = pick_everyday(df, cap=5, seed=1)
    assert out.groupby(["user", "country"]).size().max() <= 2
    assert out["user"].value_counts().max() <= 6 and out["country"].value_counts().max() <= 5
    near = df.assign(latitude=0.0)  # all in one spot: one photo per photographer
    assert len(pick_everyday(near, cap=5, seed=1)) == 3


def test_no_two_sets_share_file_names():
    every = [*DATASETS.values(), *SEALED.values()]  # encodings are saved under the list's name, results under the tag
    assert len({d.sample.stem for d in every}) == len({d.tag for d in every}) == len(every)


def test_unseen_set_has_only_new_photographers():
    from astrolabe.sealed import pick_unseen

    n = 60
    df = pd.DataFrame({"id": [str(i) for i in range(n)], "latitude": [i * 1.0 for i in range(n)], "longitude": 0.0,
                       "country": "KE", "sequence": [f"s{i}" for i in range(n)],
                       "creator_username": ["known", "ann", "bo"] * 20})
    used = df[df["id"] == "1"]
    out = pick_unseen(df, used, {"known"}, cap=8, per_user=5, seed=0)
    assert set(out["creator_username"]) == {"ann", "bo"} and "1" not in set(out["id"])
    assert len(out) <= 8 and out["creator_username"].value_counts().max() <= 5
