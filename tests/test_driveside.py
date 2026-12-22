import cv2
import numpy as np
import pandas as pd
import pytest
import torch

from astrolabe.driveside import DriveSide, left_logit, split, weights


def frame(n=400):
    rng = np.random.default_rng(0)
    c = np.array(["US", "US", "US", "JP", "GB"])[np.arange(n) % 5]
    return pd.DataFrame({"id": [str(i) for i in range(n)], "country": c, "drives_left": np.isin(c, ["JP", "GB"]),
                         "latitude": rng.uniform(-60, 60, n), "longitude": rng.uniform(-170, 170, n)})


def test_split_keeps_held_out_countries_and_map_cells_apart():
    df = frame()
    df = pd.concat([df, df.assign(id=df["id"] + "b", latitude=df["latitude"] + 1e-5)], ignore_index=True)
    s = split(df, ["GB"], 0.2)
    assert (s[df["country"] == "GB"] == "held_out").all() and not (s[df["country"] != "GB"] == "held_out").any()
    n = len(df) // 2
    assert (s[:n].to_numpy() == s[n:].to_numpy()).mean() > 0.99
    assert 0.1 < (s[df["country"] != "GB"] == "val").mean() < 0.3


def test_weights_draw_both_sides_equally():
    df = frame()
    w = weights(df)
    assert w.sum() == pytest.approx(1)
    assert w[df["drives_left"]].sum() == pytest.approx(0.5)


def test_mirror_swaps_the_label_with_the_picture(tmp_path):
    im = np.zeros((320, 500, 3), np.uint8)
    im[:, :250] = 255  # bright on the left
    cv2.imwrite(str(tmp_path / "a.png"), im)
    ds = DriveSide(pd.DataFrame({"path": ["a.png"], "drives_left": [True]}), tmp_path, 64, 96, train=True)
    torch.manual_seed(0)
    seen = set()
    for _ in range(40):
        x, y = ds[0]
        bright_left = x[:, :50, :30].float().mean() > x[:, :50, -30:].float().mean()
        assert bool(bright_left) == bool(y == 1)
        seen.add(float(y))
    assert seen == {0.0, 1.0}


def test_mirror_image_gets_the_opposite_answer():
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 5), torch.nn.ReLU(), torch.nn.Flatten(), torch.nn.LazyLinear(1))
    x = torch.randn(3, 3, 16, 24)
    assert torch.allclose(left_logit(net, x), -left_logit(net, x.flip(3)), atol=1e-6)


def test_grad_cam_shape_and_mirror():
    import timm

    from astrolabe.driveside import grad_cam

    torch.manual_seed(0)
    net = timm.create_model("convnext_atto", pretrained=False, num_classes=1).eval()
    x = torch.randn(2, 3, 64, 96)
    base, cam = grad_cam(net, x)
    assert base.shape == (2,) and cam.shape == (2, 2, 3) and (cam >= 0).all()
    # The mirrored photo gets the opposite answer from the mirrored places.
    base2, cam2 = grad_cam(net, x.flip(3))
    assert torch.allclose(base, -base2, atol=1e-5) and torch.allclose(cam.flip(2), cam2, atol=1e-5)
    assert all(p.grad is None for p in net.parameters())


def test_country_folds_cover_every_country_once_and_balance():
    from astrolabe.driveside import country_folds

    rng = np.random.default_rng(0)
    n = {f"{'L' if i < 20 else 'R'}{i}": int(rng.integers(5, 400)) for i in range(80)}
    df = pd.DataFrame([{"country": c, "drives_left": c[0] == "L"} for c, k in n.items() for _ in range(k)])
    f = country_folds(df, 5)
    assert sorted(c for g in f for c in g) == sorted(n)
    assert f == country_folds(df.sample(frac=1, random_state=1), 5)
    for side in "LR":
        size = [sum(n[c] for c in g if c[0] == side) for g in f]
        assert max(size) < 1.25 * min(size)
