from pathlib import Path

import pandas as pd
import pytest
import torch
import torch.nn.functional as F


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("experiments").resolve()))
    import component_study

    return component_study


def test_common_line_under_sign_changes(study):
    fixed = torch.eye(4, 8)
    bases = {"en": fixed, "fr": fixed[[0, 1, 2, 2, 3]], "zh": -fixed}
    directions, sites = study.consensus(bases)
    torch.testing.assert_close(directions, fixed)
    for result in sites.values():
        assert result["exact_at_tolerance"]
        assert result["mean_overlap_squared"] == pytest.approx(1)
    bases["fr"][2].zero_()
    bases["fr"][2, 6] = 1
    _, sites = study.consensus(bases)
    assert sites["noun"]["mean_overlap_squared"] == pytest.approx(5 / 6)
    assert not sites["noun"]["exact_at_tolerance"]


def test_orthogonal_split_and_equal_strength(study):
    gen = torch.Generator().manual_seed(33)
    basis = F.normalize(torch.randn(5, 48, generator=gen), dim=-1)
    lines = F.normalize(torch.randn(4, 48, generator=gen), dim=-1)
    _, mixing = study.projection(basis, "fr")
    full = torch.randn(16, 5, 48, generator=gen)
    parts = study.components(full, lines, mixing, 30)
    assert set(parts) == set(study.ARMS)
    torch.testing.assert_close(parts["shared"] + parts["residual"], full)
    projected, _ = study.decompose(parts["residual"], lines, mixing)
    torch.testing.assert_close(
        projected, torch.zeros_like(projected), atol=2e-6, rtol=0
    )
    torch.testing.assert_close(parts["shared"][:, 2], parts["shared"][:, 3])
    for arm in ("shared_matched", "residual_matched", "random"):
        torch.testing.assert_close(study.norm(parts[arm]), study.norm(full))


def test_cluster_gaps(study):
    data = pd.DataFrame(
        [
            {
                "world_id": str(i),
                "donor": str(i ^ 1),
                "valid": 1,
                "win": 1,
                "full": i % 2,
                "joint": i % 2,
            }
            for i in range(8)
        ]
    )
    summary = study.interval(data)
    assert summary["clusters"] == 4
    assert summary["iia"] == 1
    assert (
        summary["joint"] == summary["minus_full_lo"] == summary["minus_full_hi"] == 0.5
    )
