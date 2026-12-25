import numpy as np
import pytest
from PIL import Image

from astrolabe.fusion import FusionModel
from astrolabe.views import average, cropped_away, saved, views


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


def test_saved_views_come_from_either_folder_and_missing_photos_are_refused(tmp_path):
    for folder, ids in (("views", ["a", "b"]), ("views_test", ["c"])):
        (tmp_path / folder).mkdir()
        lats = np.array([[[ord(i) * 10 + v] for v in range(5)] for i in ids], float)
        np.savez(tmp_path / folder / "plonk_set.npz", ids=np.array(ids), lats=lats)
    got = saved("set", "plonk", ["c", "a"], tmp_path)
    assert set(got) == {"a", "c"}
    assert got["c"]["lats"].ravel().tolist() == [990, 991, 992]  # the extra middle draws stay out
    with pytest.raises(ValueError, match="1 everyday photos"):
        saved("set", "plonk", ["a", "z"], tmp_path)


def test_only_clearly_everyday_photos_are_read_whole_with_their_own_weights():
    gate = {"coef": [1.0], "intercept": 0.0, "mean": [0.0], "scale": [1.0], "normalize": False}
    d = {"sources": ["a"], "settings": {}, "recipes": {"road": [1.0], "everyday": [2.0]},
         "gate": gate, "switch": "zero-shot", "gate_input": {}}
    old, new = FusionModel(d), FusionModel(d | {"whole": {"below": 0.1, "recipes": {"road": [1.0], "everyday": [4.0]}}})
    assert not old.reads_whole(0.0) and new.reads_whole(0.099) and not new.reads_whole(0.1)
    assert new.weights_for(0.0) == pytest.approx([4.0]) and old.weights_for(0.0) == pytest.approx([2.0])
    assert new.weights_for(0.5) == pytest.approx(old.weights_for(0.5))
