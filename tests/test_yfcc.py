import io
import tarfile

import numpy as np
import pandas as pd
import pytest
from PIL import Image, ImageDraw, ImageFilter

from astrolabe import yfcc


def scene(seed: int, size=(500, 375)) -> Image.Image:
    """A made-up picture with big soft shapes, as photos have."""
    r = np.random.default_rng(seed)
    im = Image.fromarray(r.integers(0, 255, (6, 8, 3), np.uint8)).resize(size, Image.BICUBIC)
    d = ImageDraw.Draw(im)
    for _ in range(12):
        x, y, w, h = r.integers(0, size[0]), r.integers(0, size[1]), *r.integers(20, 150, 2)
        d.rectangle((int(x), int(y), int(x + w), int(y + h)), fill=tuple(int(v) for v in r.integers(0, 255, 3)))
    return im.filter(ImageFilter.GaussianBlur(1))


def looks(ims):
    return np.array([yfcc.look(im) for im in ims], np.uint64)


def test_photo_key_drops_the_leading_zero_of_each_byte():
    # md5("x") is 9dd4e461268c8034f5c8564e155c67a6 (no small byte); md5("a") is 0cc175b9c0f1b6a831c399e269772661
    assert yfcc.photo_key("x") == "9dd4e461268c8034f5c8564e155c67a6"
    assert yfcc.photo_key("a") == "cc175b9c0f1b6a831c399e269772661"
    assert yfcc.photo_url("abcdef01").endswith("/data/images/abc/def/abcdef01.jpg")


def test_split_is_fixed_and_about_90_5_5():
    got = pd.Series([yfcc.split_of(f"{i}@N00") for i in range(20_000)]).value_counts(normalize=True)
    assert abs(got["train"] - 0.9) < 0.01 and abs(got["val"] - 0.05) < 0.01 and abs(got["dev"] - 0.05) < 0.01
    # A change of rule would move photographers between train and dev, so known answers are pinned.
    assert [yfcc.split_of(f"{i}@N00") for i in (0, 1, 12, 31, 33, 34)] == ["train", "dev", "dev", "dev", "val", "val"]


@pytest.mark.parametrize("path, ok", [("by/2.0", "CC BY 2.0"), ("by-sa/2.0", "CC BY-SA 2.0"), ("by-nc/2.0", None),
                                      ("by-nd/2.0", None), ("by-nc-sa/2.0", None), ("by-nc-nd/2.0", None)])
def test_only_open_licences(path, ok):
    assert yfcc.licence_of("some name", f"http://creativecommons.org/licenses/{path}/") == ok


def test_no_licence_is_not_open():
    assert yfcc.licence_of("", "") is None and yfcc.licence_of("All rights reserved", None) is None


def test_junk_positions():
    lat = [48.8584, 0, 0.00001, 40, 91, np.nan, 12.5, 0.5]
    lon = [2.2945, 0, 0.00001, -100, 10, 5, 12.5, 100.25]
    assert yfcc.real_spot(lat, lon).tolist() == [True, False, False, False, False, False, False, True]


def shots(rows):
    return pd.DataFrame(rows, columns=["id", "uid", "lat", "lon", "taken"])


def test_bursts():
    df = shots([("1", "u", 10.0, 10.0, 0), ("2", "u", 10.0, 10.0, 60), ("3", "u", 10.0, 10.0, 500),
                ("4", "u", 10.0, 10.0, 601), ("5", "u", 10.02, 10.0, 602), ("6", "v", 10.0, 10.0, 0)])
    assert sorted(yfcc.drop_bursts(df)["id"]) == ["1", "4", "5", "6"]
    undated = shots([("1", "u", 10.0, 10.0, np.nan), ("2", "u", 10.0, 10.0, np.nan), ("3", "u", 11.0, 10.0, np.nan)])
    assert sorted(yfcc.drop_bursts(undated)["id"]) == ["1", "3"]


def pool(seed=0, n=20_000):
    r = np.random.default_rng(seed)
    cell = np.minimum(r.geometric(0.05, n), 80)
    return pd.DataFrame({"id": [str(i) for i in range(n)], "uid": [f"u{int(v)}" for v in r.zipf(1.5, n) % 900],
                         "cell": [f"c{c}" for c in cell], "country": [f"k{c % 4}" for c in cell]})


def test_caps_hold_and_row_order_does_not_matter():
    df = pool()
    a = yfcc.spread(yfcc.cap_people(df, 1, 5, 50), 800, 40, 1)
    b = yfcc.spread(yfcc.cap_people(df.sample(frac=1, random_state=5), 1, 5, 50), 800, 40, 1)
    assert set(a["id"]) == set(b["id"])
    assert a.groupby(["uid", "cell"]).size().max() <= 5 and a.groupby("uid").size().max() <= 50
    assert a["country"].value_counts().max() <= 800 and a["cell"].value_counts().max() <= 40


def test_quiet_places_are_used_before_the_city_gets_more():
    df = pd.DataFrame({"id": [str(i) for i in range(1010)], "uid": [f"u{i}" for i in range(1010)],
                       "cell": ["city"] * 1000 + ["village"] * 10, "country": "X"})
    got = yfcc.spread(yfcc.cap_people(df, 0), 50, 1000, 0)["cell"].value_counts()
    assert got["village"] == 10 and got["city"] == 40


def test_near_copies_are_found_after_resizing_and_recompressing():
    ims = [scene(i, (1024, 768)) for i in range(60)]
    tests = looks(ims)
    for size, q in (((500, 375), 92), ((320, 240), 60), ((1024, 768), 30)):
        again = []
        for im in ims:
            buf = io.BytesIO()
            im.resize(size, Image.LANCZOS).save(buf, "JPEG", quality=q)
            again.append(Image.open(buf))
        assert yfcc.copies(looks(again), tests).all()
    assert not yfcc.copies(looks([scene(i) for i in range(1000, 1300)]), tests).any()


def test_copies_of_nothing():
    assert yfcc.copies(np.zeros((0, 2), np.uint64), np.zeros((3, 2), np.uint64)).tolist() == []


def test_saved_photo_carries_only_the_picture():
    im = scene(3, (1200, 900))
    exif = Image.Exif()
    exif[0x010F] = "SecretCamera"
    buf = io.BytesIO()
    im.save(buf, "JPEG", exif=exif, comment=b"SecretComment", icc_profile=b"SecretProfile" * 20)
    data, w, h = yfcc.clean_jpeg(Image.open(buf))
    assert (w, h) == (500, 375) and b"Secret" not in data
    assert not Image.open(io.BytesIO(data)).getexif()


def test_shards_read_the_right_photo_for_each_row(tmp_path):
    (tmp_path / "shards").mkdir()
    rows = []
    with tarfile.open(tmp_path / "shards" / "000.tar", "w", format=tarfile.USTAR_FORMAT) as tar:
        for i in range(6):
            data = yfcc.clean_jpeg(Image.new("RGB", (100, 80), (i * 40, 0, 0)))[0]
            info = tarfile.TarInfo(f"{i}.jpg")
            info.size, offset = len(data), tar.offset + tarfile.BLOCKSIZE
            tar.addfile(info, io.BytesIO(data))
            rows.append((str(i), "train" if i % 2 else "val", 0, offset, len(data)))
    pd.DataFrame(rows, columns=["id", "split", "shard", "offset", "size"]).to_parquet(tmp_path / "shards" / "000.parquet")
    train = yfcc.Shards("train", home=tmp_path)
    assert len(train) == 3
    for i in range(3):
        im, row = train[i]
        assert abs(im.getpixel((50, 40))[0] - int(row["id"]) * 40) <= 3
    with pytest.raises(FileNotFoundError):
        yfcc.Shards("train", [5], home=tmp_path)
