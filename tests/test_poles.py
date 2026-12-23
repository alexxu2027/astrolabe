import numpy as np
import pandas as pd
import pytest

from astrolabe.poles import Cuts, beside, cut_boxes, fold_of, letterbox, log_ratio, per_photo


def test_the_box_beside_keeps_size_and_height_and_misses_every_pole():
    poles = np.array([[100, 50, 140, 300], [300, 0, 330, 500], [600, 400, 640, 500]], float)
    lefts = []
    for seed in range(300):
        x0, y0, x1, y1 = beside((95, 40, 145, 310), poles, 800, seed)
        assert (x1 - x0, y0, y1) == (pytest.approx(50), 40, 310) and x0 >= 0 and x1 <= 800 + 1e-9
        assert all(x1 <= p[0] + 1e-9 or x0 >= p[2] - 1e-9 for p in poles[:2])
        lefts.append(x0)
    assert min(lefts) < 50 and max(lefts) > 700  # drawn from all free places
    assert any(560 < x < 640 for x in lefts)  # the third pole is lower down, so it isn't in the way
    assert beside((10, 0, 90, 100), np.array([[10, 0, 90, 100]]), 100, 0) is None


def test_only_sure_tall_poles_are_cut_and_doubtful_ones_are_still_avoided():
    row = lambda i, s, x0, y0, x1, y1: dict(id=i, score=s, x0=x0, y0=y0, x1=x1, y1=y1, width=400, height=512)
    b = pd.DataFrame([row("a", 0.5, 10, 100, 30, 300), row("a", 0.3, 50, 0, 390, 512), row("b", 0.5, 10, 100, 30, 150),
                      *[row("c", 0.4 + k / 100, 40 * k, 0, 40 * k + 10, 200) for k in range(5)]])
    d = cut_boxes(b)
    assert d["id"].tolist() == ["a", "c", "c", "c"]
    assert np.isnan(d["c0"][0])  # the doubtful box fills the only room
    assert d["score"][1:].tolist() == pytest.approx([0.44, 0.43, 0.42])


def test_a_photographer_always_has_the_same_fold():
    assert fold_of("someone") == fold_of("someone")
    assert {fold_of(f"u{i}") for i in range(200)} == set(range(5))


def test_letterbox_keeps_the_shape():
    out = letterbox(np.zeros((200, 20, 3), np.uint8), 384, 128)
    black = np.argwhere(out[:, :, 0] == 0)
    assert out.shape == (384, 128, 3) and np.ptp(black[:, 0]) + 1 == 384 and np.ptp(black[:, 1]) + 1 == 38


def test_log_ratio_takes_out_how_common_a_country_is_and_skips_unseen_ones():
    seen = np.array([900, 100, 2])
    shares = np.log(np.array([[0.9, 0.1, 0.5]]))  # just the training shares: the photo said nothing
    assert log_ratio(shares, seen, 1.0) == pytest.approx(np.zeros((1, 3)))
    up = log_ratio(np.log(np.array([[0.5, 0.5, 0.9]])), seen, 1.0)[0]
    assert up == pytest.approx([np.log(0.5 / 0.9), np.log(5), 0])


def test_poles_in_one_photo_are_averaged():
    names, v = per_photo(["b", "a", "b"], np.array([[1.0, 0], [5, 5], [3, 2]]))
    assert names.tolist() == ["a", "b"] and v.tolist() == [[5, 5], [2, 1]]


def test_the_control_reads_the_box_beside(tmp_path, monkeypatch):
    import cv2

    monkeypatch.setattr("astrolabe.poles.BIG", tmp_path)
    (tmp_path / "train512" / "00").mkdir(parents=True)
    im = np.zeros((512, 600, 3), np.uint8)
    im[:, 300:] = 255
    cv2.imwrite(str(tmp_path / "train512" / "00" / "a.jpg"), im)
    df = pd.DataFrame([dict(id="a", shard="00", country="FR", x0=10, y0=0, x1=110, y1=300, c0=400, c1=0, c2=500, c3=300)])
    pole, off = (Cuts(df, ["DE", "FR"], 384, 128, False, c)[0] for c in (False, True))
    assert pole[0].max() == 0 and off[0].min() >= 250 and pole[1] == off[1] == 1


@pytest.mark.parametrize("reads_poles", [True, False])
def test_the_verdict_needs_the_pole_models_to_beat_the_controls(tmp_path, monkeypatch, reads_poles):
    import sys
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    sys.modules.pop("train_poles", None)
    import train_poles as T

    monkeypatch.setattr(T, "RUNS", tmp_path)
    rng = np.random.default_rng(0)
    codes = [f"C{k:02d}" for k in range(12)]
    d = pd.DataFrame({"id": [f"{i:04d}" for i in range(1500)], "who": [f"u{i % 150}" for i in range(1500)],
                      "country": rng.choice(codes, 1500)})
    d["fold"] = d["who"].map(fold_of)
    for kind in T.KINDS:
        for f in range(5):
            g = d[d["fold"] == f]
            z = rng.normal(size=(len(g), 12))
            hint = 1.5 if kind == "pole" and reads_poles else 0.7  # both see some background
            z[np.arange(len(g)), g["country"].map(codes.index)] += hint
            (tmp_path / f"{kind}_{f}").mkdir()
            np.savez(tmp_path / f"{kind}_{f}" / "answers.npz", ids=g["id"].to_numpy(dtype=str), logits=z,
                     seen=T.counts(d[d["fold"] != f], codes))
    out = T.check(d, codes)
    assert out["passes"] is reads_poles
    assert out["pole"]["log_ratio"] > 0 and out["pole_alone"]["low"] > 0


def test_answers_become_a_clue_only_where_there_is_a_pole(tmp_path, monkeypatch):
    import h3

    from astrolabe import sources
    from astrolabe.hexmap import Base
    from astrolabe.poles import answers_for

    parts = [(np.array(["a", "a"]), np.array([[2.0, -1.0], [0.0, -1.0]]), ["GB", "FR"]),
             (np.array(["c"]), np.array([[-1.0, 0.5]]), ["GB", "FR"])]
    t = answers_for(["a", "b", "c"], parts)
    assert t["poles"].tolist() == [2, 0, 1] and t["GB"].tolist() == [1.0, 0.0, -1.0]
    with pytest.raises(ValueError):
        answers_for(["a"], [parts[0], parts[0]])

    monkeypatch.setattr("astrolabe.datasets.BLURRED", tmp_path)
    (tmp_path / "poles").mkdir()
    t.to_parquet(tmp_path / "poles" / "x.parquet", index=False)
    cells = {"GB": {h3.latlng_to_cell(52, -1, 3)}, "FR": {h3.latlng_to_cell(47, 2, 3)}, "PE": {h3.latlng_to_cell(-10, -75, 3)}}
    a, b, c = sources.load_pole_clues("x", ["a", "b", "c"], list(cells))
    assert b is None and a["best"] == "GB" and c["best"] == "FR"
    base = Base(3, frozenset().union(*cells.values()))
    m = sources.text_map("poles", a, 0.05, base, cells)
    p = {k: m.prob_of_cell(next(iter(v))) for k, v in cells.items()}
    assert p["GB"] > p["PE"] > p["FR"]  # Peru can't be named by the models, so it stays in the middle
    with pytest.raises(KeyError):
        sources.load_pole_clues("x", ["never searched"], list(cells))


def test_test_photos_are_off_limits_until_the_pole_check_passes():
    from pathlib import Path

    from astrolabe.sources import TRAINED_LOADERS

    assert "poles" in TRAINED_LOADERS
    code = (Path(__file__).parents[1] / "scripts" / "predict_poles.py").read_text(encoding="utf-8")
    assert code.index('["passes"]') < code.index("ds = get(")  # the check comes before any test photo
