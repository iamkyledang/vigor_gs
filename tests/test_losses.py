"""Image-loss space: the sRGB encoding used by the losses."""

import pytest
import torch

from utils.color_utils import linear2srgb, linear2srgb_loss, srgb2linear
from utils.losses import in_loss_space


def test_loss_encoding_matches_srgb_on_the_unit_range():
    x = torch.linspace(0, 1, 1001, dtype=torch.float64)
    torch.testing.assert_close(linear2srgb_loss(x), linear2srgb(x), atol=1e-6, rtol=0)
    srgb = torch.rand(64, dtype=torch.float64)
    torch.testing.assert_close(linear2srgb_loss(srgb2linear(srgb)), srgb, atol=1e-6, rtol=0)


def test_loss_encoding_keeps_finite_gradients_outside_the_unit_range():
    x = torch.tensor([-0.2, 0.0, 1e-6, 0.0031308, 0.5, 1.0, 1.5, 4.0], dtype=torch.float64, requires_grad=True)
    y = linear2srgb_loss(x)
    y.sum().backward()
    assert torch.isfinite(x.grad).all()
    assert (x.grad > 0).all()  # monotone everywhere: a render brighter than white is still pulled down
    assert x.grad[0] == pytest.approx(12.92) and x.grad[-1] == pytest.approx(1.055 / 2.4)
    assert y[-1] > 1.0  # extrapolated, not clamped


def test_loss_space_switch():
    image = torch.rand(3, 4, 4)
    assert in_loss_space(image, 'linear') is image
    torch.testing.assert_close(in_loss_space(image, 'srgb'), linear2srgb(image))
    with pytest.raises(ValueError):
        in_loss_space(image, 'log')
