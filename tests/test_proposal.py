from pathlib import Path

import pandas as pd


def test_two_box(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("experiments").resolve()))
    from proposal import episodes, prompts
    from proposal_probes import validate

    rows = list(episodes())
    assert len(rows) == 1344
    validate(pd.DataFrame(rows).assign(tokens=1))
    trials = list(prompts(rows))
    assert len(trials) == len({r["render_id"] for r in trials}) == 5184
    for r in trials:
        target = (
            r["physical"]
            if r["query"] != "observer" or r["visible"]
            else 1 - r["physical"]
        )
        assert r["codes"][target] == r["gold"]
    for row in rows:
        assert row["text"][-1] in ".。"


def test_external_rule(monkeypatch):
    monkeypatch.syspath_prepend(str(Path.cwd()))
    import numpy as np
    import pytest

    from experiments.proposal_analysis import composed, effect

    assert composed(np.array([0, 0, 1, 1]), [False, True, False, True]).tolist() == [
        1,
        0,
        0,
        1,
    ]
    with pytest.raises(ValueError):
        effect(pd.Series([1, 2]), pd.Series([1, 2], index=[1, 0]))


def test_literal_swap(monkeypatch):
    monkeypatch.syspath_prepend(str(Path.cwd()))
    import torch

    from experiments.proposal_exchange import axis, donor_text, intervention

    h = torch.tensor([[-2.0, 3.0], [2.0, 3.0]])
    w = axis(h, torch.tensor([False, True]))
    random = torch.tensor([0.0, 1.0])
    donor = torch.tensor([1.0, -4.0])
    edited = intervention(h, w, donor, random, "swap")
    sham = intervention(h, w, donor, random, "random")
    assert torch.allclose(edited @ w, donor)
    assert torch.allclose(edited[:, 1], h[:, 1])
    assert torch.allclose(sham @ w, h @ w)
    assert torch.allclose((edited - h).norm(dim=1), (sham - h).norm(dim=1))
    for language in ["fr", "en"]:
        assert (
            len({donor_text(language, i, v) for i in range(16) for v in [True, False]})
            == 32
        )


def test_witness_pairs(monkeypatch):
    monkeypatch.syspath_prepend(str(Path.cwd()))
    from experiments.proposal_witness import rows_for_test

    rows = pd.DataFrame(rows_for_test())
    assert len(rows) == rows.render_id.nunique() == 1536
    for _, pair in rows.groupby(["language", "world_id", "last"]):
        a, b = pair.itertuples()
        assert a.visible != b.visible and a.gold != b.gold
        assert a.text != b.text and sorted(a.text) == sorted(b.text)
        assert a.text[len(a.story) :] == b.text[len(b.story) :]
