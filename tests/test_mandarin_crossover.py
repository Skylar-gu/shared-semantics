from pathlib import Path

import pytest
import torch


def test_reciprocal_controls_are_per_history(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("experiments").resolve()))
    from mandarin_crossover import crossover

    gen = torch.Generator().manual_seed(7)
    a, b, u = [torch.randn((6, 4, 8), generator=gen) for _ in range(3)]
    result = crossover(a, b, u)

    def norm(x):
        return x.norm(dim=(1, 2), keepdim=True)

    def proj(x):
        return (u * x).sum((1, 2), keepdim=True) / norm(u) ** 2 * u

    for name, x, y in (("en_zh", a, b), ("zh_en", b, a)):
        z = result[name + "_length"]
        torch.testing.assert_close(norm(z), norm(y))
        torch.testing.assert_close(z / norm(z), x / norm(x))
        h = result[name + "_axis"]
        torch.testing.assert_close(proj(h), proj(y))
        torch.testing.assert_close(h - proj(h), x - proj(x))
    a[2] = 0
    with pytest.raises(ValueError):
        crossover(a, b, u)


def test_gain_is_fit_only_on_qualification_inputs(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("experiments").resolve()))
    from mandarin_gain import gains

    vals = {
        k: torch.zeros((96, 2, 4)) for k in ("recipient-zh", "donor-en", "donor-zh")
    }
    vals["donor-en"][:, 0] = 2
    vals["donor-en"][:, 1] = 3
    vals["donor-zh"][:] = 1
    for v in vals.values():
        v[48:] = torch.nan
    torch.testing.assert_close(gains(vals), torch.tensor([3.0, 2.0]))
