import h3
import numpy as np

from astrolabe.fusion import CountryTable, stack
from astrolabe.hexmap import Base, from_points
from astrolabe.why import confidence_word, explain_photo, language_name

RES = 3


def setup():
    base = Base(RES)
    paris, nyc = h3.latlng_to_cell(48.8, 2.3, RES), h3.latlng_to_cell(40.7, -74.0, RES)
    table = CountryTable({"FR": set(h3.grid_disk(paris, 2)), "US": set(h3.grid_disk(nyc, 2))})
    near_paris = from_points([48.8] * 5, [2.3] * 5, np.ones(5), res=RES, bandwidth_km=50, background=0.01, base=base)
    near_nyc = from_points([40.7] * 5, [-74.0] * 5, np.ones(5), res=RES, bandwidth_km=50, background=0.01, base=base)
    return base, table, near_paris, near_nyc


def test_confidence_words():
    assert confidence_word(0.9) == "confident"
    assert confidence_word(0.6) == "fairly sure"
    assert confidence_word(0.2) == "unsure"


def test_agreeing_sources_give_a_confident_answer():
    _, table, a, _ = setup()
    st = stack([a, a])
    out = explain_photo(st, [1.0, 1.0], table, g=0.95, sources=["plonk", "geoclip"])
    assert out["country"] == "FR" and out["word"] == "confident"
    assert out["line"].startswith("Confident: France")
    assert "road photo" in out["line"] and "Main support:" in out["line"] and "Other views" not in out["line"]


def test_disagreement_is_named_and_clue_that_did_not_fire_is_skipped():
    _, table, a, b = setup()
    st = stack([a, b, None])
    out = explain_photo(st, [2.0, 0.5, 1.0], table, g=0.1, sources=["geoclip", "plonk", "script"])
    assert out["country"] == "FR"
    assert "everyday photo" in out["line"]
    assert "Other views: PLONK (road-trained) leaned towards United States." in out["line"]
    assert [p["source"] for p in out["parts"]] == ["geoclip", "plonk"]


def test_unsure_when_split():
    _, table, a, b = setup()
    st = stack([a, b])
    out = explain_photo(st, [0.05, 0.05], table, g=0.5, sources=["geoclip", "plonk"])
    assert out["word"] == "unsure" and out["line"].startswith("Not sure.")
    assert "either" in out["line"] or "or an everyday one" in out["line"]


def test_text_is_described():
    _, table, a, _ = setup()
    st = stack([a])
    text = {"script": {"code": "Thai"}, "place": {"names": ["Bangkok"]}}
    out = explain_photo(st, [1.0], table, g=0.9, sources=["plonk"], text=text)
    assert 'Text in the photo: Thai writing and the name "Bangkok".' in out["line"]


def test_languages_and_scripts_are_named():
    _, table, a, _ = setup()
    text = {"script": {"code": "Thaa"}, "language": {"code": "de"}}
    out = explain_photo(stack([a]), [1.0], table, g=0.9, sources=["plonk"], text=text)
    assert "Text in the photo: Thaana writing and text in German." in out["line"]
    assert language_name("el") == "Greek"
    assert language_name("sw") == "Swahili"
    assert language_name("zz") == "zz"
