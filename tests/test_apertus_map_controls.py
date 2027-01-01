from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture
def controls(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments import apertus_map_controls

    return apertus_map_controls


def test_shuffled_map_changes_histories_and_breaks_visibility(controls):
    seen = set()
    for seed in controls.SEEDS:
        idx = controls.shuffled_pairs(96, seed)
        np.testing.assert_array_equal(np.sort(idx), np.arange(192))
        assert not np.any(idx[::2] // 2 == np.arange(96))
        assert np.all(idx[::2] // 2 == idx[1::2] // 2)
        assert np.count_nonzero(idx[::2] % 2) == 48
        seen.add(tuple(idx))
    assert len(seen) == 3
    with pytest.raises(ValueError):
        controls.shuffled_pairs(95, 0)


def test_fixed_change_is_a_signed_addition_for_every_question(controls):
    vector = torch.tensor([1.0, 2.0, -3.0, 4.0])
    fitting = (
        torch.arange(96, dtype=torch.float)
        .repeat_interleave(2)[:, None]
        .expand(-1, 4)
        .clone()
    )
    fitting[1::2] += vector
    assert torch.equal(controls.fixed_change(fitting), vector)
    before = torch.arange(32, dtype=torch.float).view(8, 4)
    after = controls.shifted(before, [False] * 4 + [True] * 4, vector)
    assert torch.equal(after[:4], before[:4] + vector)
    assert torch.equal(after[4:], before[4:] - vector)
    with pytest.raises(ValueError):
        controls.fixed_change(fitting[:-1])


def test_recount_rejects_question_specific_edits(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from audit_apertus_transfer import verify_question_invariance

    before = np.zeros((2, 2, 4, 4), dtype=np.float32)
    before[:, :, 2, 0] = 0.125
    fixed = np.ones_like(before)
    fixed[:, 1] *= -1
    verify_question_invariance(before, before + fixed, additive=True)
    verify_question_invariance(before, fixed, additive=False)
    # Swapping these two semantics would hide different changes by question.
    with pytest.raises(AssertionError):
        verify_question_invariance(before, fixed, additive=True)
    with pytest.raises(AssertionError):
        verify_question_invariance(before, before + fixed, additive=False)
    fixed[1, 0, 3, 2] += 0.001
    with pytest.raises(AssertionError):
        verify_question_invariance(before, before + fixed, additive=True)
    with pytest.raises(AssertionError):
        verify_question_invariance(before, fixed, additive=False)
