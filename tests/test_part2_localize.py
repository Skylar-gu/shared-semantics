from pathlib import Path


def test_paired_swaps(monkeypatch):
    monkeypatch.syspath_prepend(str(Path.cwd()))
    import torch

    from experiments.part2 import position_index, swap_positions

    b = [{"positions": {"end": [-2]}} for _ in range(2)]
    idx = position_index(b, "end", "cpu")
    h = torch.arange(16).reshape(2, 4, 2).float()
    old = h.clone()
    swap_positions(h, idx)
    assert h[:, 2].equal(old.flip(0)[:, 2])
    assert h[:, [0, 1, 3]].equal(old[:, [0, 1, 3]])
    swap_positions(h, idx)
    assert h.equal(old)
    swap_positions(h, idx, torch.eye(2))
    assert torch.allclose(
        (h - old).norm(dim=-1),
        (old - old.flip(0)).norm(dim=-1) * torch.tensor([0, 0, 1, 0]),
    )


def test_two_witness_outcomes(monkeypatch):
    monkeypatch.syspath_prepend(str(Path.cwd()))
    import pandas as pd

    from experiments.part2 import compare, scan_world
    from experiments.part2_stories import episodes, prompts

    stories = list(episodes("localize"))
    assert sum(map(scan_world, stories)) == 288
    frame = pd.DataFrame(prompts(stories[:4]))
    frame = frame.assign(pred=frame.gold, correct=True, margin=1, span=1)
    edit = frame.copy()
    flip = edit["query"].isin(["observer", "other"])
    edit.loc[flip, "margin"] = -1
    edit.loc[flip, "pred"] = "changed"
    out = compare(frame, edit)
    assert out["eligible"] == out["wins"] == 8
    assert out["joint"] == out["joint_eligible"] == 4
    edit.loc[0, "margin"] = 0
    out = compare(frame, edit)
    assert (out["ties"], out["wins"], out["joint"]) == (1, 7, 3)
