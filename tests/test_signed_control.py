from pathlib import Path

import pytest
import torch


def test_sign_only(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("experiments").resolve()))
    from signed_control import fit_stats, fixed_shift

    x = torch.zeros(128, 4)
    x[1::2, 0] = 2
    mean, n = fit_stats(x)
    keys = [("w", v, q) for v in (False, True) for q in range(4)]
    z = fixed_shift(keys, mean, "fixed")
    assert torch.equal(z[:4], x[1:2].expand(4, -1))
    assert torch.equal(z[:4], -z[4:])
    assert torch.equal(z, -fixed_shift(keys, mean, "inverted"))
    assert torch.equal(z, fixed_shift(keys, mean, "mean_length", n))
    assert torch.equal(
        z * 2, fixed_shift(keys, mean, "donor_length", torch.full((8,), 4.0))
    )
    with pytest.raises(ValueError):
        fixed_shift(keys, mean, "fixed", n)
    with pytest.raises(ValueError):
        fixed_shift(keys, mean, "donor_length", n)


def test_prefix_difference(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("experiments").resolve()))
    from destination_timing import difference

    x = torch.zeros(4, 5, 2)
    x[2:] = 1
    dx = difference(x, [2, 5])
    assert dx[0, :3].sum() == 0 and dx[0, 3:].sum() == 4 and dx[1].sum() == 10
    with pytest.raises(ValueError):
        difference(x, [6, 3])
