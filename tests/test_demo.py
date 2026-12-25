"""The demo's front door: what it refuses, what it strips, and that it keeps nothing."""

import io

import pytest
from PIL import Image

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from astrolabe import borders, demo  # noqa: E402


def photo(size=(300, 200), kind="JPEG", **kw) -> bytes:
    f = io.BytesIO()
    Image.new("RGB", size, (90, 120, 60)).save(f, kind, **kw)
    return f.getvalue()


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(borders, "outlines", lambda: [[0, 0, 1, 1, 2, 0]])
    seen = []

    def answer(im):
        seen.append(im)
        return {"photo": im, "country": "Jamaica"}

    c = TestClient(demo.make_app(answer), base_url="http://127.0.0.1")
    c.seen = seen
    return c


def send(c, data, kind="image/jpeg", **headers):
    return c.post("/answer", content=data, headers={"Content-Type": kind, **headers})


def test_a_photo_gets_an_answer_that_is_not_cached(client):
    r = send(client, photo())
    assert r.status_code == 200 and r.json()["country"] == "Jamaica" and r.json()["photo"].startswith("data:image/jpeg")
    assert r.headers["cache-control"] == "no-store" and "default-src 'none'" in r.headers["content-security-policy"]


def test_hidden_data_is_stripped_and_the_photo_turned_upright(client):
    exif = Image.Exif()
    exif[0x0112] = 6  # lying on its side
    exif.get_ifd(0x8825)[1] = "N"  # a GPS field
    assert send(client, photo(exif=exif)).status_code == 200
    im = client.seen[0]
    assert im.size == (200, 300) and not im.getexif() and not im.info


@pytest.mark.parametrize("data,status", [
    (b"", 422), (b"not a photo", 422), (photo()[:200], 422), (photo(kind="GIF"), 422), (photo((20, 20)), 422), (photo((2000, 100)), 422),
    (b"\xff" * (demo.BYTES + 1), 413)])
def test_bad_files_are_refused_politely(client, data, status):
    r = send(client, data)
    assert r.status_code == status and r.json()["detail"].endswith(".") and not client.seen


def test_too_many_pixels_are_refused_before_unpacking(client, monkeypatch):
    monkeypatch.setattr(demo, "PIXELS", 10_000)
    assert send(client, photo()).status_code == 422 and not client.seen


def test_only_photos_and_only_this_address(client):
    assert send(client, photo(), "text/plain").status_code == 415
    assert send(client, photo(), Host="evil.example").status_code == 400
    assert client.get("/secret.js").status_code == 404 and not client.seen


def test_the_limit_is_per_visitor_and_passes():
    now = [0.0]
    lim = demo.Limiter(2, lambda: now[0])
    assert lim.ok("a") and lim.ok("a") and not lim.ok("a") and lim.ok("b")
    now[0] = 61
    assert lim.ok("a") and set(lim.seen) == {"a"}


def test_a_failure_says_nothing_about_the_photo(monkeypatch, capsys):
    monkeypatch.setattr(borders, "outlines", lambda: [])

    def broken(im):
        raise RuntimeError("secret place")

    r = send(TestClient(demo.make_app(broken), base_url="http://127.0.0.1"), photo())
    assert r.status_code == 500 and "secret" not in r.text + "".join(capsys.readouterr())


def test_the_pages_are_served(client):
    for path in ("/", "/globe.js", "/demo.js", "/land"):
        assert client.get(path).status_code == 200
