import csv
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]


def test_a_colour_needs_a_manual_or_two_agreeing_sources(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    sys.modules.pop("build_line_colours", None)
    from build_line_colours import OUT, one, rows, verdict

    assert [verdict("", v) for v in (["y", "y"], ["y", ""], ["y", "w"], ["m", "y"], ["", ""])] == \
        ["y", "single", "mixed", "mixed", "unknown"]
    assert verdict("w", ["y", "y"]) == "w" and verdict("m", ["w", "w"]) == "mixed"
    assert one({"y"}) == "y" and one({"y", "w"}) == one({"o"}) == "m" and one(set()) == ""
    with OUT.open(encoding="utf-8", newline="") as f:
        assert list(csv.DictReader(f)) == rows()  # the saved table is what the script makes
