import pytest
import torch
from torch import nn

from shared_computation import mapping, patch
from shared_computation.das import DAS, require_fit
from shared_computation.evaluate import metrics, paired_gap


def test_projection():
    h, donor = torch.tensor([[2.0, 3.0]]), torch.tensor([[4.0, 7.0]])
    u = torch.tensor([[1.0], [0.0]])
    assert torch.equal(patch.replace(h, donor, u), torch.tensor([[4.0, 3.0]]))
    u = DAS(8, 3).basis()
    h, donor = torch.randn(4, 8), torch.randn(4, 8)
    out = patch.replace(h, donor, u)
    torch.testing.assert_close(out @ u, donor @ u)
    complement = torch.eye(8) - u @ u.T
    torch.testing.assert_close(out @ complement, h @ complement)
    assert torch.equal(patch.replace(h, h, u), h)
    assert torch.equal(patch.contrast(h, h * 0, u), h)
    torch.testing.assert_close(out, patch.contrast(h, donor - h, u))
    noise = patch.random_shift(out - h, torch.Generator().manual_seed(0))
    torch.testing.assert_close(noise.norm(dim=-1), (out - h).norm(dim=-1))


def test_mapping():
    x = torch.randn(100, 4, generator=torch.Generator().manual_seed(1))
    u, v = DAS(9, 4).basis(), DAS(7, 4).basis()
    q = DAS(4, 4).basis().detach()
    y = x @ q + 3.0
    fitted, error = mapping.fit_map(x, y, range(100), range(100))
    torch.testing.assert_close(fitted, q)
    assert error < 1e-5
    assert (mapping.procrustes(x, y.flip(0)) - q).norm() > 0.5
    delta = x @ u.T
    h = torch.zeros(100, 7)
    torch.testing.assert_close(mapping.mapped(h, delta, u, v, fitted), x @ q @ v.T)
    torch.testing.assert_close(
        mapping.mapped(delta, delta, u, u, torch.eye(4)),
        patch.contrast(delta, delta, u),
    )
    with pytest.raises(ValueError):
        mapping.fit_map(x, y, range(100), range(99))
    with pytest.raises(ValueError):
        require_fit(["fit", "locked"], {"fit"})


@pytest.mark.parametrize("as_tuple", [False, True])
def test_hook(as_tuple):
    class Layer(nn.Module):
        def forward(self, h):
            return (h, "metadata") if as_tuple else h

    layer = Layer()
    h = torch.arange(24.0).reshape(2, 4, 3)
    with patch.at_positions(layer, [2, -1], lambda x: x + 1):
        output = layer(h)
    if as_tuple:
        assert output[1] == "metadata"
        output = output[0]
    expected = torch.arange(24.0).reshape_as(h)
    expected[[0, 1], [2, 3]] += 1
    assert torch.equal(output, expected)
    with (
        pytest.raises(RuntimeError),
        patch.at_positions(layer, [0, 1], lambda x: x * 2),
    ):
        raise RuntimeError()
    assert not layer._forward_hooks
    assert torch.equal(h, torch.arange(24.0).reshape_as(h))


@pytest.mark.parametrize("rank", [1, 4])
def test_frozen_gradient(rank):
    model = nn.Sequential(nn.Linear(6, 6), nn.Linear(6, 2)).requires_grad_(False)
    weights = [p.clone() for p in model.parameters()]
    align = DAS(6, rank)
    optimizer = torch.optim.AdamW(align.parameters(), lr=1e-3, weight_decay=0)
    x = torch.randn(2, 3, 6)
    delta = torch.randn(2, 6, requires_grad=True)
    with patch.at_positions(model[0], [1, 2], lambda h: h):
        noop = model(x)
    assert torch.equal(model(x), noop)
    with patch.at_positions(model[0], [1, 2], lambda h: align(h, delta)):
        logits = model(x)
    logits.square().mean().backward()
    assert align.A.grad.norm() > 0
    assert delta.grad is None
    optimizer.step()
    for before, after in zip(weights, model.parameters()):
        assert after.grad is None and torch.equal(before, after)


def test_metrics():
    def row(i, world, pred, goal="B", **kwargs):
        return dict(
            pair_id=i,
            world_id=world,
            clean="A",
            gold="A",
            cf_gold=goal,
            pred=pred,
            donor_ok=i != 3,
            **kwargs,
        )

    rows = [
        row(0, 0, "B"),
        row(1, 0, "B"),
        row(2, 1, "A"),
        row(3, 2, "A"),
        row(4, 2, "A", "A"),
        row(5, 2, "B", "A"),
        row(6, 0, "B", "A", control_valid=False),
    ]
    result = metrics(rows)
    assert result["iia"] == 2 / 3 and result["iia_unconditional"] == 0.5
    assert result["specificity"] == 0.5 and result["n_vacuous"] == 1
    assert result["n_eligible_worlds"] == 2
    cross = [dict(r, pred="A") for r in reversed(rows)]
    gap = paired_gap(rows, cross)
    assert gap["n"] == 3 and gap["n_worlds"] == 2
    assert gap["gap"] == 2 / 3 and gap["upper95"] == 1
    assert paired_gap(rows, rows)["ci95"] == [0, 0]
    assert paired_gap(rows, cross, conditioned=False)["gap"] == 0.5
    with pytest.raises(ValueError):
        paired_gap(rows, cross[1:])
    with pytest.raises(ValueError):
        paired_gap(rows, cross + cross)
