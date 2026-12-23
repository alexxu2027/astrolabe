import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from omegaconf import OmegaConf
from PIL import Image

from astrolabe import driveside as D
from astrolabe.calibrate import sigmoid


class Lean(torch.nn.Module):
    """Votes for the left by how much brighter the photo's left half is."""

    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, x):
        half = x.shape[3] // 2
        return self.scale * (x[..., :half].mean((1, 2, 3)) - x[..., half:].mean((1, 2, 3)))[:, None]


def test_a_live_photo_gets_the_average_of_the_models(tmp_path, monkeypatch):
    cfg = OmegaConf.create({"height": 32, "width": 48})
    monkeypatch.setattr(D, "load_fold_models", lambda folder, dev: ([Lean(1.0), Lean(3.0)], cfg))
    with pytest.raises(FileNotFoundError):
        D.LiveDriveSide(tmp_path, tmp_path / "none.json", "cpu")
    (tmp_path / "s.json").write_text(json.dumps({"temperature": 2.0}))
    live = D.LiveDriveSide(tmp_path, tmp_path / "s.json", "cpu")
    a = np.zeros((400, 600, 3), np.uint8)
    a[:, :300] = 255
    left, right = live([Image.fromarray(a), Image.fromarray(a[:, ::-1])], ["GB", "FR", "AQ"])
    z = D.fold_logits(live.models, torch.stack([D.prepare(a, 32, 48)]), "cpu")[0]
    assert z[1] == pytest.approx(3 * z[0]) and left["p_left"] == pytest.approx(sigmoid(float(z.mean()) / 2.0), abs=1e-4)
    assert left["p_left"] == pytest.approx(1 - right["p_left"], abs=1e-4)
    assert left["lik"]["GB"] > left["lik"]["AQ"] > left["lik"]["FR"]


def test_live_scoring_uses_only_photos_no_model_trained_on(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    sys.modules.pop("score_drive_side_live", None)
    from score_drive_side_live import unseen_by_all

    rng = np.random.default_rng(0)
    df = pd.DataFrame({"id": [str(i) for i in range(3000)], "latitude": rng.uniform(-50, 60, 3000),
                       "longitude": rng.uniform(-170, 170, 3000), "country": rng.choice(list("ABCDEFGHIJ"), 3000)})
    df["drives_left"] = df["country"].isin(list("ABC"))
    ids = set(unseen_by_all(df, 0.05)["id"])
    assert 80 < len(ids) < 250
    for fold in D.country_folds(df, 5):
        assert not ids & set(df["id"][D.split(df, fold, 0.05) == "train"])
