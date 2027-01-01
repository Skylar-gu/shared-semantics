import numpy as np
import pytest
import torch

from shared_computation.negation import pairing, residual, shifts, span_residual


def test_projection_and_degeneracy():
    x = torch.tensor([2.0, 3.0])
    assert torch.equal(residual(x, torch.tensor([2.0, 0.0])), torch.tensor([0.0, 3.0]))
    with pytest.raises(ValueError):
        residual(x, x * 0)
    with pytest.raises(ValueError):
        span_residual(x, torch.stack([x, x]))


def test_control_geometry():
    rng = torch.Generator().manual_seed(7)
    a, p = torch.randn(2, 4, 50, generator=rng)
    means = torch.randn(32, 2, 4, 50, generator=rng)
    edits = shifts(a, p, means)
    d = means[:, 1] - means[:, 0]
    assert (edits["minus_mean"] * d.mean(0)).sum().abs() < 1e-5
    assert (edits["minus_liking"] * p).sum().abs() < 1e-5
    assert (edits["per_token"] * d.mean(0)).sum(-1).abs().max() < 1e-5
    assert (edits["minus_span"] * d).sum((1, 2)).abs().max() < 1e-5
    for target, sham in [
        ("minus_mean", "angle_control"),
        ("minus_span", "span_angle_control"),
    ]:
        torch.testing.assert_close(edits[target].norm(), edits[sham].norm())
        torch.testing.assert_close((edits[target] * a).sum(), (edits[sham] * a).sum())
        torch.testing.assert_close(edits[target + "_scaled"].norm(), a.norm())
    for groups in pairing():
        for i, group in enumerate(groups):
            np.testing.assert_array_equal(
                np.sort(group.flatten()), np.arange(i * 8, (i + 1) * 8)
            )
