import numpy as np
import pytest
from PIL import Image

from astrolabe.views import average, cropped_away, views


@pytest.mark.parametrize("size", [(300, 100), (100, 300), (101, 100), (100, 100)])
def test_views_are_squares_that_reach_both_ends(size):
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w]
    im = Image.fromarray(np.stack([xx % 256, yy % 256, (xx // 256) + 2 * (yy // 256)], -1).astype(np.uint8))
    mid, a, b = views(im)
    assert all(v.size == (100, 100) for v in (mid, a, b))
    assert a.getpixel((0, 0)) == im.getpixel((0, 0)) and b.getpixel((99, 99)) == im.getpixel((w - 1, h - 1))
    assert mid.getpixel((0, 0)) == im.getpixel(((w - 100) // 2, (h - 100) // 2))


def test_average_keeps_the_total_and_counts_views_equally():
    lats, lons, w = average([([1, 2], [3, 4], [0.5, 0.5]), ([5, 6], [7, 8], [0.9, 0.1])])
    assert lats.tolist() == [1, 2, 5, 6] and lons.tolist() == [3, 4, 7, 8]
    assert w == pytest.approx([0.25, 0.25, 0.45, 0.05])


def test_cropped_away():
    assert cropped_away((400, 300)) == pytest.approx(0.25) and cropped_away((300, 300)) == 0
