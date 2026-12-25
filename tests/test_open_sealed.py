import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def S(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "scripts"))
    sys.modules.pop("open_sealed", None)
    import open_sealed as S

    from astrolabe.datasets import Dataset
    from astrolabe.sealed import fingerprint

    sets = {n: Dataset(n, tmp_path / f"{n}.csv", tmp_path, f"_{n}", n) for n in ("sealed_road", "sealed_everyday")}
    log = {}
    for n, ds in sets.items():
        ds.sample.write_text("id\n1\n")
        (tmp_path / "faces").mkdir(exist_ok=True)
        (tmp_path / "faces" / f"{n}.csv").write_text("id\n")
        log[n] = {"sha256": fingerprint(ds.sample), "opened": []}
    (tmp_path / "log.json").write_text(json.dumps(log))
    for k, v in {"SEALED": sets, "FACES": tmp_path / "faces", "LIST": tmp_path / "log.json", "RESULTS": tmp_path}.items():
        monkeypatch.setattr(S, k, v)
    return S


def test_every_safeguard_stops_an_opening(S, tmp_path):
    files = {"fusion_model.json": "a"}
    log = json.loads(S.LIST.read_text())
    ok = dict(log=log, files=files, head="c1", dirty="", pushed=True, rehearsed=files)
    assert S.in_the_way(**ok) == []
    for change in (dict(rehearsed=None), dict(rehearsed={"fusion_model.json": "b"}), dict(dirty=" M scripts/fuse.py"),
                   dict(pushed=False), dict(files={"x": "missing"}, rehearsed={"x": "missing"})):
        assert len(S.in_the_way(**ok | change)) == 1, change
    (tmp_path / "sealed_road.csv").write_text("id\n2\n")
    assert "fingerprint" in S.in_the_way(**ok)[0]


def test_an_opening_is_recorded_first_and_happens_once(S):
    files = {"fusion_model.json": "a"}
    S.record(json.loads(S.LIST.read_text()), files, "c1", finished=False)
    log = json.loads(S.LIST.read_text())
    now = dict(log=log, files=files, head="c1", dirty=" M eval/sealed.json", pushed=True, rehearsed=files)
    assert S.in_the_way(**now) == []  # a stopped run may go on
    assert S.in_the_way(**now | dict(dirty=" M eval/sealed.json\n M scripts/fuse.py")) == ["some changes are not committed"]
    assert any("already opened" in w for w in S.in_the_way(**now | dict(head="c2")))
    S.record(log, files, "c1", finished=True)
    log = json.loads(S.LIST.read_text())
    assert len(log["sealed_road"]["opened"]) == 1
    assert any("already opened" in w for w in S.in_the_way(**now | dict(log=log)))
    code = Path(S.__file__).read_text(encoding="utf-8")
    assert code.index("record(log, files, head, finished=False)") < code.index("run_models(name, clues)\n        out")


def test_the_report_drops_a_clue_that_does_not_help(S, tmp_path):
    rng = np.random.default_rng(0)
    out = {}
    for n in S.SEALED:
        d = pd.DataFrame({"id": range(200), "country": rng.choice(["FR", "GB", "PE"], 200), "guess": "FR", "miss_km": 100.0,
                          "photographer": rng.integers(0, 50, 200), "sure": rng.random(200), "log_score": -5.0,
                          "log_score_without_good": -5.2, "log_score_without_bad": -5.0})
        d.attrs["summary"] = {"best_cell_median_miss_km": 100.0, "times_blind": 9.0, "cover50": 0.5, "cover90": 0.9}
        out[n] = S.report(n, d, ["good", "bad"])
    stays = S.verdicts(out, ["good", "bad"])
    assert stays == {"good": True, "bad": False}
    S.write(out, stays, {}, "abcdef1234567")
    text = (tmp_path / "sealed.md").read_text(encoding="utf-8")
    assert "| bad |" in text and "| no |" in text and "+0.200" in text


def test_each_clue_is_judged_on_the_photos_it_is_meant_for(S):
    gains = lambda side, everyday: {"clue_gain": {"drive_side": {"gain": side}, "everyday": {"gain": everyday}}}
    clues = ["drive_side", "everyday"]
    assert S.verdicts({"sealed_road": gains(0.1, -0.1), "sealed_everyday": gains(-0.1, 0.1)}, clues) == dict.fromkeys(clues, True)
    assert S.verdicts({"sealed_road": gains(-0.1, 0.1), "sealed_everyday": gains(0.1, -0.1)}, clues) == dict.fromkeys(clues, False)
