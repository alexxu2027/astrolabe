import numpy as np
import pandas as pd
import torch

from astrolabe.scene import KINDS, OUTPUTS, parts, scene_loss, score, targets, usable_codes


def frame(n=600):
    rng = np.random.default_rng(0)
    return pd.DataFrame({"climate": rng.choice([0, 3, 26, 13], n, p=[0.1, 0.5, 0.39, 0.01]),
                         "land_cover": rng.choice([1, 2], n), "soil": rng.choice([0, 9], n), "dist_sea": rng.random(n)})


def test_missing_and_rare_codes_are_not_learned():
    df = frame()
    u = usable_codes(df, 50)
    assert u == {"climate": [3, 26], "land_cover": [1, 2], "soil": [9]}
    y = targets(df, u)
    assert set(y[:, 0]) == {-1, 3, 26} and (y[df["soil"] == 0, 2] == -1).all()


def test_perfect_and_blind_answers_score_as_they_should():
    df = frame()
    u = usable_codes(df, 50)
    y = targets(df, u)
    out = np.zeros((len(df), OUTPUTS), np.float32)
    at = 0
    for j, n in enumerate(KINDS.values()):
        have = y[:, j] >= 0
        out[np.flatnonzero(have), at + y[have, j].astype(int)] = 5
        at += n
    out[:, -1] = y[:, -1]
    common = {"climate": 3, "land_cover": 1, "soil": 9}
    r = score(out, y, u, common)
    assert all(r[k]["accuracy"] == 1 for k in KINDS) and r["sea"]["median_error_log10"] == 0
    blind = score(np.zeros_like(out), y, u, common)
    assert blind["climate"]["accuracy"] == blind["climate"]["commonest"] and blind["climate"]["per_code"] == 0.5


def test_loss_ignores_missing_labels():
    out = torch.randn(4, OUTPUTS, requires_grad=True)
    y = torch.tensor([[-1, -1, -1, 0.0]] * 4)
    scene_loss(out, y, 0.05).backward()
    assert parts(out.grad)["climate"].abs().sum() == 0 and parts(out.grad)["sea"].abs().sum() > 0
