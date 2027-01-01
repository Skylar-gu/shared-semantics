from pathlib import Path


def test_gain(monkeypatch):
    monkeypatch.syspath_prepend(str(Path.cwd()))
    import torch

    from experiments.apertus_gain import gain_edit

    h = torch.tensor([[3.0, 2.0]])
    u = torch.tensor([1.0, 0.0])
    r = torch.tensor([0.0, 1.0])
    d = torch.tensor([-1.0])
    assert gain_edit(h, u, d, r, "swap", 0).equal(h)
    assert gain_edit(h, u, d, r, "swap", 1).tolist() == [[-1.0, 2.0]]
    assert gain_edit(h, u, d, r, "swap", 2).tolist() == [[-5.0, 2.0]]
    assert gain_edit(h, u, d, r, "random", 2).tolist() == [[3.0, -6.0]]
