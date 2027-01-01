"""Role definitions, pairing and fit-only readout checks."""

from pathlib import Path

import numpy as np
import pytest


def test_part2_roles(monkeypatch):
    monkeypatch.syspath_prepend(str(Path.cwd()))
    from experiments import part2_read as analysis
    from experiments import part2_stories as dataset

    records = [
        r
        for r in dataset.prompts(dataset.episodes("fit"))
        if r["query"] in ("observer", "other")
    ]
    t = analysis.metadata(records, "fit")
    assert len(t) == 2304
    for row in t.itertuples():
        a = next(n for n in row.opening if n != row.agents[2])
        assert (a in row.text[len(row.story) :]) == row.asked_a
        assert row.a_visible == (row.access if row.asked_a else not row.access)
        assert row.codes[row.belief] == row.gold
    grouped = t.groupby("story_id")[["a_visible", "access", "belief", "role"]].nunique()
    assert (grouped.a_visible == 1).all()
    assert (grouped[["access", "belief", "role"]] == 2).all().all()
    with pytest.raises(ValueError):
        analysis.metadata(records[:-1], "fit")
    with pytest.raises(ValueError):
        analysis.metadata(records, "localize")
    with pytest.raises(ValueError):
        analysis.metadata(records, "dev")


def test_part2_paired_scores(monkeypatch):
    monkeypatch.syspath_prepend(str(Path.cwd()))
    from experiments.part2_read import metrics

    y = np.tile([0, 1], 384)
    output = y.copy()
    output[[0, 1, 7, 10]] = 1 - output[[0, 1, 7, 10]]
    s = metrics(y, output)
    assert s["n_correct"] == 764 and s["n_both_correct"] == 381
    assert s["n_last_negative"] == 191 and s["n_last_positive"] == 190
    assert s["n_changed"] == 384 and s["n_both_orders"] == 189
    assert s["n_all_correct"] == 94


def test_readout_synthetic_features(monkeypatch):
    """One matched layer with perfectly informative vectors and zero text signal."""
    monkeypatch.syspath_prepend(str(Path.cwd()))
    import pandas as pd
    import torch
    from threadpoolctl import threadpool_limits

    from experiments import part2_read as analysis
    from experiments import part2_stories as dataset

    monkeypatch.setattr(analysis, "LAYERS", [15])
    records = []
    for split in ("fit", "localize"):
        for q in dataset.prompts(dataset.episodes(split)):
            if q["query"] in ("observer", "other"):
                records.append({**q, **analysis.recode(q)})
    t = pd.DataFrame(records).sample(frac=1, random_state=33).reset_index(drop=True)
    t["story_tokens"] = t.story.str.len()
    t["query_tokens"] = t.text.str.len()
    x = torch.zeros((len(t), 1, 2, 3), dtype=torch.bfloat16)
    for i, labels in enumerate(
        [["a_visible", "belief", "last"], ["access", "belief", "asked_a"]]
    ):
        x[:, 0, i] = torch.tensor(t[labels].to_numpy(dtype=float), dtype=torch.bfloat16)
    with threadpool_limits(limits=2):
        results = analysis.evaluate(t, x)
    assert set(results.scope) == {"A", "both", "A_matched"}
    activation = results[results.method == "activation"]
    assert len(activation) == 50 and activation.accuracy.eq(1).all()
    surface = results[
        ~results.method.isin(["activation", "shuffled"]) & (results.label == "access")
    ]
    assert surface.n_both_correct.eq(0).all()
    assert not results.isna().any().any()
