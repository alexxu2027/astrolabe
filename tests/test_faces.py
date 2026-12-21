import numpy as np
from PIL import Image

from astrolabe.faces import BLOCKS, MARGIN, blur_boxes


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
