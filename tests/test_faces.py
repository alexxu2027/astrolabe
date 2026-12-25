from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from astrolabe.faces import BLOCKS, MARGIN, blur_boxes, unturn


def noise(size=(200, 160)):
    rng = np.random.default_rng(0)
    return Image.fromarray(rng.integers(0, 256, (size[1], size[0], 3), dtype=np.uint8))


def test_blur_wipes_the_detail_and_leaves_the_rest_alone():
    im = noise()
    out = np.asarray(blur_boxes(im, np.array([[80, 60, 40, 40, 0.9]]))).astype(int)
    src = np.asarray(im).astype(int)
    assert out[70:90, 90:110].std() < 0.4 * src[70:90, 90:110].std()
    m = int(40 * MARGIN) + 1
    keep = np.ones(src.shape[:2], bool)
    keep[60 - m:100 + m, 80 - m:120 + m] = False
    assert (out[keep] == src[keep]).all()


def test_blur_keeps_only_a_few_blocks_of_information():
    # Two faces with the same block averages must blur to the same thing.
    a = np.zeros((100, 100, 3), np.uint8)
    a[::2] = 200
    b = np.zeros((100, 100, 3), np.uint8)
    b[1::2] = 200
    box = np.array([[25, 25, 50, 50, 1.0]])
    inner = slice(40, 60)
    pa, pb = (np.asarray(blur_boxes(Image.fromarray(x), box)).astype(int)[inner, inner] for x in (a, b))
    assert np.abs(pa - pb).max() <= 12
    assert BLOCKS <= 6


def test_blur_handles_boxes_off_the_edge_and_no_boxes():
    im = noise()
    assert blur_boxes(im, np.array([[-30, -30, 50, 50, 1.0], [190, 150, 60, 60, 1.0], [500, 500, 9, 9, 1.0]])).size == im.size
    assert (np.asarray(blur_boxes(im, np.zeros((0, 5)))) == np.asarray(im)).all()


def test_blur_does_not_change_the_original():
    im = noise()
    before = np.asarray(im).copy()
    blur_boxes(im, np.array([[10, 10, 50, 50, 1.0]]))
    assert (np.asarray(im) == before).all()


def make_set(tmp_path):
    from astrolabe.datasets import Dataset

    noise().save(tmp_path / "a.png")
    noise().save(tmp_path / "b.png")
    csv = tmp_path / "faces.csv"
    csv.write_text("id,width,height,x,y,w,h,score\n1,200,160,80,60,40,40,0.9\n2,200,160,,,,,\n")
    return Dataset("t", tmp_path / "s.csv", tmp_path, "", "test"), csv


def test_photos_come_back_blurred_and_unsearched_ones_are_refused(tmp_path):
    from astrolabe.datasets import Photos

    ds, csv = make_set(tmp_path)
    photos, plain = Photos(ds, csv), np.asarray(noise())
    assert (np.asarray(photos.open("1", "a.png")) != plain).any()
    assert (np.asarray(photos.open("2", "b.png")) == plain).all()
    with pytest.raises(KeyError):
        photos.open("3", "a.png")
    with pytest.raises(FileNotFoundError):
        Photos(ds, tmp_path / "none.csv")


def test_no_script_opens_evaluation_photos_directly():
    # fetch_full_size.py and road_line_trial.py blur what they save; find_poles.py only reads what fetch_full_size.py saved.
    # These do the finding, measuring and blurring; seal_everyday.py saves new downloads without their metadata;
    # object_trial.py uses photos outside every test set and blurs each one before the detector sees it.
    # worth_views.py only reads each photo's size.
    # fetch_yfcc.py blurs new downloads before saving them, and only fingerprints test photos, to leave out near-copies.
    allowed = {"find_faces.py", "blur_cost.py", "build_train_set.py", "seal_everyday.py", "object_trial.py",
               "fetch_full_size.py", "road_line_trial.py", "find_poles.py", "fetch_yfcc.py", "worth_views.py"}
    for f in (Path(__file__).parents[1] / "scripts").glob("*.py"):
        if f.name not in allowed:
            assert "Image.open" not in f.read_text(encoding="utf-8"), f.name


@pytest.mark.parametrize("quarter", [1, 3])
def test_boxes_from_a_turned_photo_land_in_the_right_place(quarter):
    a = np.zeros((60, 100), np.uint8)
    a[10:25, 70:90] = 1  # left 70, top 10, width 20, height 15
    ys, xs = np.nonzero(np.rot90(a, quarter))
    b = np.array([[xs.min(), ys.min(), np.ptp(xs) + 1, np.ptp(ys) + 1, 0.9]], float)
    assert unturn(b, quarter, 100, 60).tolist() == [[70, 10, 20, 15, 0.9]]
