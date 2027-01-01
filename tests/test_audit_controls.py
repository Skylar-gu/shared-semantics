"""Regression cases for common analysis errors in the December 31 audit."""

import numpy as np
import pandas as pd
import pytest

from shared_computation.audit_controls import (
    compare_swap,
    crossfit_center,
    linked_overlap,
    paired_geometry,
    rival_rules,
    role_scores,
    verify_binary,
)


@pytest.fixture
def edits():
    return pd.DataFrame(
        {
            "world_id": ["x", "x", "y", "y", "z", "z"],
            "last": [True] * 6,
            "query": ["observer"] * 6,
            "visible": [0, 1] * 3,
            "gold": ["A", "B"] * 3,
            "margin": [0, 1, 1, 1, -1, 1],
            "correct": [True] * 4 + [False, True],
            "paired": [-1, -1, -1, 0, -1, -1],
            "random": [1, 1, 1, 1, -1, 1],
        }
    )


def test_swap_forced_tie_selection_and_spurious_hits(edits):
    d = {r["rule"]: r for r in compare_swap(edits.sample(frac=1, random_state=0))}
    assert d["historical"]["n"] == 4 and d["historical"]["paired"] == 3
    assert d["strict"]["n"] == 2 and d["strict"]["paired"] == 1
    assert d["strict"]["paired_ties"] == 1
    assert np.isnan(d["strict"]["lo"])
    assert d["all"]["n"] == 6 and d["all"]["paired"] == 5
    assert d["all"]["random"] == 1 and d["all"]["random_strict_changes"] == 0
    assert d["all"]["paired_strict_changes"] == 3
    assert d["all"]["worlds"] == 3 and d["all"]["represented_worlds"] == 3
    assert d["clean_strict"]["n"] == 4 and d["clean_strict"]["paired"] == 3


@pytest.mark.parametrize(
    "column,value", [("visible", 1), ("gold", "B"), ("last", False), ("random", np.nan)]
)
def test_bad_partner_or_control_is_rejected(edits, column, value):
    edits.loc[0, column] = value
    with pytest.raises(ValueError):
        compare_swap(edits)


def test_wrong_person_recency_and_reality_are_separate():
    frame = pd.DataFrame(
        {
            "access": ["10", "10", "00", "10"],
            "query": ["A", "B", "A", "B"],
            "order": ["AB", "AB", "AB", "BA"],
            "destination": [1, 1, 1, 1],
        }
    )
    rules = rival_rules(frame)
    assert rules["belief"].tolist() == [1, 0, 0, 0]
    assert rules["reality"].tolist() == [1, 1, 1, 1]
    assert rules["other"].tolist() == [0, 1, 0, 1]
    assert rules["last"].tolist() == [0, 0, 0, 1]
    assert rules["any"].tolist() == [1, 1, 0, 1]
    assert rules["both"].tolist() == [0, 0, 0, 0]
    frame["gold"] = ["B", "A", "A", "A"]
    frame["pred"] = ["B", "A", "B", "A"]
    frame["logits"] = [[0, 1], [1, 1], [0, 1], [1, 0]]
    frame["correct"] = [True, True, False, True]
    frame["margin"] = [1, 0, -1, 1]
    rows = role_scores(frame, ["A", "B"])
    d = next(
        r for r in rows if r["rule"] == "reality" and r["subset"] == "disagreement"
    )
    assert (d["n"], d["ties"], d["rule_strict"], d["belief_strict"]) == (3, 1, 1, 1)
    frame.loc[2, "margin"] = 1
    with pytest.raises(ValueError):
        verify_binary(frame, ["A", "B"])


def test_pooled_variants_and_balanced_mention_order():
    states = np.array([[[0, 4], [2, 4]], [[0, 0], [2, 0]]])
    out = paired_geometry(states, [True, False])
    np.testing.assert_array_equal(out["visibility"], [2, 0])
    np.testing.assert_array_equal(out["mover_first"], [0, 4])
    with pytest.raises(ValueError):
        paired_geometry(states, [False, False])


def test_threshold_offset_never_fitted_on_the_scored_world():
    y = [1, 3, 7, 9]
    w = ["a", "a", "b", "b"]
    np.testing.assert_array_equal(crossfit_center(y, w, [0, 0, 1, 1]), [-7, -5, 5, 7])
    with pytest.raises(ValueError):
        crossfit_center(y, w, [0, 1, 0, 1])


def test_reciprocal_units_and_qualification_overlap():
    q = pd.DataFrame(
        {"world_id": ["a", "b"], "prompt_checksum": ["1", "2"], "donor": ["b", "a"]}
    )
    d = q.copy()
    assert linked_overlap(q, d) == {
        "clusters": 1,
        "worlds": 2,
        "prompts": 2,
        "worlds_reused": 2,
        "prompts_reused": 2,
    }
    with pytest.raises(ValueError, match="overlap"):
        linked_overlap(q, d, require_fresh=True)
    with pytest.raises(ValueError, match="overlap"):
        linked_overlap(q.assign(world_id=["c", "d"]), d, require_fresh=True)
    with pytest.raises(ValueError, match="reciprocal"):
        linked_overlap(q, d.assign(donor=["b", "b"]))


def test_reviewed_evidence_denominators():
    """The small reviewed CSVs can be checked without any model or run cache."""
    from pathlib import Path

    evidence = (
        Path(__file__).resolve().parents[1] / "reports/evidence/dec31/audit-controls"
    )
    swaps = pd.read_csv(evidence / "swaps.csv")
    assert len(swaps) == 12
    all_cases = swaps[swaps.rule == "all"]
    assert all_cases.n.eq(768).all() and all_cases.worlds.eq(96).all()
    for arm in ("paired", "random"):
        assert (swaps[arm] + swaps[arm + "_ties"] <= swaps.n).all()
        assert (swaps[arm + "_strict_changes"] <= swaps[arm]).all()
    roles = pd.read_csv(evidence / "roles.csv")
    cases = roles[roles.subset == "disagreement"]
    assert (cases.ties + cases.rule_strict + cases.belief_strict == cases.n).all()
    thresholds = pd.read_csv(evidence / "threshold.csv")
    changed = thresholds[thresholds.changed > 0]
    assert (changed[["crossfit", "frozen"]].max(axis=1) <= changed.ordered).all()
    overlaps = pd.read_csv(evidence / "reused.csv")
    assert overlaps.clusters.eq(28).all() and overlaps.worlds_reused.eq(56).all()
    assert overlaps.prompts_reused.eq(448).all()
    assert overlaps.changed.sum() == 672 and overlaps.all_strict.sum() == 668
