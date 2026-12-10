"""Tests for the pieces that don't need model weights or the dataset."""

import sys

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from astrolabe.countries import CountryLookup, country_name
from astrolabe.priors.osv5m_baseline_prior import preprocess
from astrolabe.priors.plonk_prior import _density_weights


@pytest.fixture
def tiny_labels(tmp_path):
    rows = [
        ("a", 48.85, 2.35, "FR"), ("b", 43.30, 5.37, "FR"),       # Paris, Marseille
        ("c", 52.52, 13.40, "DE"), ("d", 48.14, 11.58, "DE"),     # Berlin, Munich
        ("e", -21.11, 55.53, "RE"),                               # Réunion
        ("f", 64.0, -179.9, "RU"), ("g", 64.0, 179.9, "RU"),      # both sides of the dateline
        ("skip", 0.0, 0.0, "XX"),
    ]
    f = tmp_path / "labels.csv"
    pd.DataFrame(rows, columns=["id", "latitude", "longitude", "country"]).to_csv(f, index=False)
    return f


def test_country_lookup_nearest_and_exclusion(tiny_labels):
    lk = CountryLookup(tiny_labels, exclude_ids=["skip"])
    got = lk.country_of([48.9, 52.0, -21.0, 0.1], [2.4, 13.0, 55.5, 0.1])
    assert list(got[:3]) == ["FR", "DE", "RE"]
    assert got[3] != "XX"  # excluded rows never answer


def test_country_centres_handle_the_dateline(tiny_labels):
    c = CountryLookup(tiny_labels).centres().set_index("country")
    # The mean of 179.9 and -179.9 is the dateline, not Greenwich.
    assert abs(abs(c.loc["RU", "lon"]) - 180) < 0.5
    assert c.loc["RE", "name"] == "Réunion"


def test_country_names_are_prompt_friendly():
    assert country_name("KR") == "South Korea"
    assert country_name("US") == "United States"
    assert country_name("ZZ") == "ZZ"


def test_density_weights_prefer_the_cluster():
    lats = np.array([10.0, 10.1, 10.2, -40.0])
    lons = np.array([20.0, 20.1, 19.9, 100.0])
    w = _density_weights(lats, lons, bandwidth_km=100)
    assert w.sum() == pytest.approx(1)
    assert np.argmin(w) == 3


@pytest.mark.parametrize("size", [(640, 480), (300, 900), (224, 224)])
def test_osv5m_preprocess_shape_and_scale(size):
    im = Image.new("RGB", size, (124, 116, 104))  # roughly the CLIP mean colour
    x = preprocess(im)
    assert x.shape == (3, 224, 224)
    assert np.abs(x).max() < 0.05


def test_torchvision_stand_in_keeps_transformers_honest():
    from astrolabe.compat import allow_torchvision_import, torchvision_installed

    real = torchvision_installed()
    allow_torchvision_import()
    import torchvision  # noqa: F401  (works either way)
    from transformers.utils.import_utils import is_torchvision_available

    assert is_torchvision_available() == real
    if not real:
        assert getattr(sys.modules["torchvision"], "_astrolabe_stub", False)
