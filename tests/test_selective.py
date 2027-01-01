import torch

from shared_computation.selective import objective, project, training_panel


def test_independent_site_projection():
    delta = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]], requires_grad=True)
    basis = torch.tensor([[2.0, 0.0], [0.0, 3.0]], requires_grad=True)
    x = project(delta, basis)
    torch.testing.assert_close(x, torch.tensor([[[1.0, 0.0], [0.0, 4.0]]]))
    x.sum().backward()
    assert delta.grad is None and (basis.grad.norm(dim=-1) > 0).all()


def test_control_penalty():
    x = torch.tensor([[0.0, 3.0], [4.0, 0.0]], requires_grad=True)
    a, ce, kl = objective(x, torch.tensor([1]), x[1:].detach())
    torch.testing.assert_close(a, ce)
    b, _, kl2 = objective(x, torch.tensor([1]), x[1:].detach().flip(1))
    assert b > a and kl2 > kl


def test_train_panel():
    w, m, r = training_panel(30, "en")
    assert len(w) == 64 and len(m) == 64 and len(r) == 256
    assert all(x["split"] == "fit" for x in w)
    assert all(m[m[k]] == k and m[k] != k for k in m)


def test_preservation_is_summed_across_questions():
    target = torch.tensor([1, 0])
    x = torch.tensor([[0.0, 3.0], [4.0, 0.0], [3.0, 0.0], [0.0, 4.0]])
    ref = x[1::2].flip(1)
    _, ce, kl = objective(x, target, ref)
    batch = x.view(2, 2, 2)[:, [0, 1, 1, 1]].reshape(8, 2)
    loss, ce2, kl2 = objective(batch, target, ref.repeat_interleave(3, dim=0))
    torch.testing.assert_close(ce2, ce)
    torch.testing.assert_close(kl2, 3 * kl)
    torch.testing.assert_close(loss, ce + 6 * kl)


def test_match_norm():
    import pytest

    from shared_computation.selective import match_norm

    shift = torch.tensor([[[1.0, 0.0], [0.0, 2.0]], [[4.0, 0.0], [0.0, 0.0]]])
    ref = shift.flip(0)
    scaled = match_norm(shift, ref)
    torch.testing.assert_close(
        scaled.flatten(1).norm(dim=1), ref.flatten(1).norm(dim=1)
    )
    torch.testing.assert_close(scaled[0, 0, 0] * 2, scaled[0, 1, 1])
    with pytest.raises(ValueError):
        match_norm(torch.zeros_like(shift), ref)
