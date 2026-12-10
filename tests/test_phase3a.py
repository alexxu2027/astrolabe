import numpy as np
import pytest
from PIL import Image

from astrolabe.datasets import DATASETS, get
from astrolabe.encoders import dinov2_preprocess


def test_dinov2_preprocess_shape_and_normalisation():
    x = dinov2_preprocess(Image.new("RGB", (640, 480), (124, 116, 104)))  # about the ImageNet mean colour
    assert x.shape == (3, 336, 336) and x.dtype == np.float32
    assert np.abs(x).max() < 0.05


def test_dinov2_preprocess_takes_the_centre_square():
    # Left third red, middle third green, right third blue: the centre square is all green.
    im = Image.new("RGB", (900, 300))
    for i, c in enumerate([(255, 0, 0), (0, 255, 0), (0, 0, 255)]):
        im.paste(c, (300 * i, 0, 300 * (i + 1), 300))
    x = dinov2_preprocess(im)
    green = (1.0 - 0.456) / 0.224
    assert x[1, 5:-5, 5:-5].mean() == pytest.approx(green, rel=1e-3)


def test_dinov2_preprocess_handles_grey_and_tall_images():
    assert dinov2_preprocess(Image.new("L", (200, 500))).shape == (3, 336, 336)


def test_datasets_registry():
    assert get("osv5m").tag == ""  # Phase 1 and 2 file names unchanged
    assert get("im2gps3k").tag == "_im2gps3k"
    assert set(DATASETS) == {"osv5m", "im2gps3k"}
    with pytest.raises(ValueError):
        get("nope")
