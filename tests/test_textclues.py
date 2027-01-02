import pytest

from astrolabe import textclues as tc


def test_scripts():
    assert tc.dominant_script(["Добро пожаловать", "Hotel"]) == "Cyrl"
    assert tc.dominant_script(["нот"]) is None  # probably "HOT" misread
    assert tc.dominant_script(["東京タワー"]) == "Kana"  # any kana means Japanese
    assert tc.dominant_script(["北京"]) == "Hani"
    assert tc.dominant_script(["서울"]) == "Hang"
    assert tc.dominant_script(["Coca-Cola", "PARKING"]) is None  # Latin alone is no clue
    assert tc.dominant_script(["Hotel ก"]) is None  # one stray character is not enough
    assert tc.dominant_script(["Хо2", "СОКА"]) is None  # Cyrillic look-alikes of Latin letters don't count
    assert tc.dominant_script(["Дорога"]) == "Cyrl"
    # Noise seen in real OCR output: other-script digits, repeated characters, low confidence, jumbles.
    assert tc.dominant_script(["٥٤ ٧٨١٥٨", "२०९"]) is None
    assert tc.dominant_script(["川川川", "ШШШ"]) is None
    assert tc.dominant_script([("ล้านบาท", 0.99), ("ಗಗ", 0.5)]) == "Thai"
    assert tc.dominant_script([("ล้านบาท", 0.6)]) is None  # not confident enough
    assert tc.dominant_script(["Добрый день", "ล้านบาท"]) is None  # no script clearly dominates
    assert tc.dominant_script(["中央特別", "あやしい船"]) == "Kana"


babel = pytest.importorskip("babel")


def test_script_likelihood_from_cldr():
    cyr = tc.script_likelihood("Cyrl")
    assert cyr["RU"] > 0.8 and cyr["BG"] > 0.8 and cyr["FR"] < 0.05
    thai = tc.script_likelihood("Thai")
    assert thai["TH"] > 0.5 and thai["VN"] < 0.05
    kana = tc.script_likelihood("Kana")
    assert kana["JP"] > 0.9 and kana["CN"] < 0.05
    han = tc.script_likelihood("Hani")
    assert han["CN"] > 0.5 and han["JP"] > 0.5 and han["KR"] < 0.5


def test_language_likelihood():
    pt = tc.language_likelihood("pt")
    assert pt["BR"] > 0.9 and pt["PT"] > 0.9 and pt["ES"] < 0.2


phonenumbers = pytest.importorskip("phonenumbers")


def test_web_endings_and_phones():
    assert tc.web_phone_countries(["www.bakery.de"]) == ["DE"]
    assert tc.web_phone_countries(["shop.com.br"]) == ["BR"]
    assert tc.web_phone_countries(["visit.co.uk"]) == ["GB"]
    assert tc.web_phone_countries(["startup.io", "brand.com", "log.in"]) == []  # vanity or generic
    assert tc.web_phone_countries(["Tel +49 30 1234"]) == ["DE"]
    assert tc.web_phone_countries(["+33 1 23"]) == ["FR"]
    assert tc.web_phone_countries(["+1 212 555"]) == ["US"]  # +1 spans many countries: main one kept


def test_capture_watermarks_are_dropped(monkeypatch):
    monkeypatch.setattr(tc, "_places", dict)  # the GeoNames file is not in the repo
    boxes = [{"text": "Fotot är insamlat av Motormännen (www.motormannen.se)", "conf": 0.9}]
    assert tc.clues_for_photo(boxes)["web_phone"] is None
    assert tc.clues_for_photo([{"text": "www.bageri.se", "conf": 0.9}])["web_phone"]["codes"] == ["SE"]
