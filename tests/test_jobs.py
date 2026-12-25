"""The job scripts survive a sleeping PC and an answer cut off half way."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


def test_a_silent_card_means_wait_not_crash(monkeypatch):
    import gpu

    def fail(*a, **k):
        raise subprocess.CalledProcessError(3221226091, "nvidia-smi")
    monkeypatch.setattr(gpu.subprocess, "run", fail)
    assert gpu.card_free() == 0.0


def test_a_cut_line_loses_only_itself(tmp_path):
    ask_vlm = pytest.importorskip("ask_vlm")
    f = tmp_path / "a.jsonl"
    f.write_bytes(b'{"id": "1", "answer": [1]}\n{"id": "2", "ans')
    ask_vlm.end_last_line(f)
    with f.open("a", encoding="utf-8") as out:
        out.write(json.dumps({"id": "2", "answer": [2]}) + "\n")
    assert ask_vlm.saved(f) == {"1": [1], "2": [2]}
    size = f.stat().st_size
    ask_vlm.end_last_line(f)
    assert f.stat().st_size == size
