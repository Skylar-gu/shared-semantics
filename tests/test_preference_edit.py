import pytest
import torch

from shared_computation.preference import geometry, shifts


def test_projection_and_length_are_distinct():
    x, y = torch.tensor([3.0, 4.0]), torch.tensor([2.0, 0.0])
    g = geometry(x, y)
    assert g["ratio"] == 2.5
    assert g["cosine"] == pytest.approx(0.6)
    assert g["projection"] == pytest.approx(1.5)
    with pytest.raises(ValueError):
        geometry(x, x * 0)


def test_edit_geometry():
    basis = torch.eye(12)[:4]
    a = torch.arange(12.0).reshape(3, 4)
    p = a.flip(0) + 1
    v = shifts(p, a, basis)
    for k in ("matched", "random", "reverse", "orthogonal"):
        torch.testing.assert_close(v[k].norm(), a.norm())
    torch.testing.assert_close(v["reverse"], -v["matched"])
    assert abs(geometry(v["orthogonal"], a)["cosine"]) < 1e-6
    torch.testing.assert_close(v["matched4"].norm(), v["seeing4"].norm())
    assert torch.equal(v["preference4"][0], p[0])
    assert not v["matched4"][1:].any()
    assert not v["clean"].any()
