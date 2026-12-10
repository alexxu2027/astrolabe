import h3
import pytest

from astrolabe.borders import COUNTRIES

pytestmark = pytest.mark.skipif(not COUNTRIES.exists(), reason="run scripts/build_borders.py first")


@pytest.fixture(scope="module")
def borders():
    from astrolabe.borders import Borders
    return Borders()


def test_countries_and_split_territories(borders):
    places = {
        (48.8566, 2.3522): "FR",     # Paris
        (40.7128, -74.0060): "US",   # New York
        (-21.1151, 55.5364): "RE",   # Reunion, split from France
        (16.2650, -61.5510): "GP",   # Guadeloupe, split from France
        (78.2232, 15.6267): "SJ",    # Svalbard, split from Norway
        (-10.4475, 105.6904): "CX",  # Christmas Island, split from Australia
        (12.1500, -68.2700): "BQ",   # Bonaire, split from the Netherlands
        (35.6762, 139.6503): "JP",   # Tokyo
    }
    lats, lons = zip(*places)
    assert list(borders.country_of(lats, lons)) == list(places.values())


def test_sea_points(borders):
    mid_atlantic = (30.0, -40.0)
    assert borders.country_of(*mid_atlantic, max_sea_km=50)[0] == ""
    assert borders.country_of(*mid_atlantic)[0] != ""  # nearest country when no limit
    # A point just off Nice is given France even with a limit.
    assert borders.country_of(43.68, 7.30, max_sea_km=25)[0] == "FR"


def test_cell_tables(borders):
    cells = borders.cells(3)
    assert h3.latlng_to_cell(48.8566, 2.3522, 3) in cells["FR"]
    assert len(cells["RE"]) >= 1 and len(cells["SX"]) >= 1  # small islands still get a cell
    land = set().union(*cells.values())
    assert 10_000 < len(land) < 20_000  # land is ~29% of Earth; coastal overlap adds some
    assert h3.latlng_to_cell(0.0, -150.0, 3) not in land  # mid-Pacific
