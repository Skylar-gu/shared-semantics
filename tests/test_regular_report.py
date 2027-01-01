"""Regression tests for the ordinary-mover reanalysis. No models are loaded."""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def report(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]))
    from experiments import regular_report

    return regular_report


def test_replay_unmarked_prompt_and_letter_keys(report, tmp_path):
    panel = []
    for i, v, q in product(
        range(96), [False, True], ("observer", "mover", "original_mover", "physical")
    ):
        j = (i % 2) ^ int(q == "observer" and not v)
        codes = [" A", " B"][:: (-1 if i % 3 else 1)]
        logits = [float(k == j) for k in range(2)]
        if q == "original_mover":
            logits.reverse()
        if q == "observer" and not v and i == 5:
            logits = [0.0, 0.0]
        panel.append(
            {
                "world_id": f"test-{i:03d}",
                "visible": v,
                "query": q,
                "codes": codes,
                "gold": codes[j],
                "physical": i % 2,
                "prompt_checksum": str(i),
                "render_id": f"{i}-{v}-{q}",
                "idx": report.PERM[i],
                "logits": logits,
                "margin": logits[j] - logits[1 - j],
            }
        )
    frame = pd.DataFrame(panel).sample(frac=1, random_state=0)
    path = tmp_path / "test.parquet"
    frame.to_parquet(path, index=False)
    base = report.load_scores(path, panel)
    valid = np.ones(96, dtype=bool)
    valid[report.PERM[5]] = False
    clean, eligible = report.behavior(base, valid)
    assert clean["original_mover"] == 0 and clean["physical"] == 192
    assert (
        clean["observer"] == 191
        and clean["observer_ties"] == 1
        and clean["paired"] == 95
    )
    assert clean["eligible"] == 190 and not eligible[5].any()
    assert clean["add_n"] == clean["remove_n"] == 95
    frame[frame["query"] != "original_mover"].to_parquet(path, index=False)
    with pytest.raises(ValueError, match="missing"):
        report.load_scores(path, panel)


def test_control_stability_threshold_and_joint_wins(report):
    margin = np.ones((96, 2, 3))
    pred = np.zeros_like(margin, dtype=int)
    base = margin, pred
    clean, eligible = report.behavior(base, np.ones(96, dtype=bool))
    unchanged, zero = report.arm_metrics(base, base, eligible, eligible)
    for count in (19, 20):
        after = pred.copy()
        after[:, :, 0] = 1
        after.reshape(-1, 3)[:count, 1] = 1
        row, rates = report.arm_metrics(
            base, (1.0 - 2 * after, after), eligible, eligible
        )
        assert row["add"] == row["remove"] == 96
        assert row["wins"] == 192 and row["joint"] == 192 - count
        assert row["original_mover_stable"] == 192 - count
        rows = {k: unchanged for k in report.ARMS}
        rows["swap"] = row
        bootstrap = {k: zero for k in report.ARMS}
        bootstrap["swap"] = rates
        result = report.gates(clean, rows, bootstrap, (row, rates))
        assert result["screen"] == (count == 19)
        assert result["gap_upper"] == 0 and result["sham_lo"] == 1
        assert not result["bounds"]
        bootstrap["random"] = rates
        assert not report.gates(clean, rows, bootstrap)["sham_pass"]


def test_conditional_transfer_requires_both_splits_and_matched_basis(report):
    rows = [
        {
            "age": age,
            "split": split,
            "source": src,
            "target": tgt,
            "basis": basis,
            "measured": True,
            "screen": True,
            "bounds": True,
        }
        for age in (4200, 15000)
        for split in report.SPLITS
        for src, tgt, basis in report.comparisons(split)
    ]
    next(
        r
        for r in rows
        if r["age"] == 15000
        and r["split"] == "select"
        and r["source"] == r["target"] == "fr"
        and r["basis"] == "local"
    ).update(screen=False, bounds=False)
    report.qualify(rows)
    for r in rows:
        if r["source"] != r["target"]:
            expected = r["age"] == 15000 and r["basis"] == "mapped"
            assert (r["status"] == "exploratory only") == expected
            assert r["qualified"] != expected


def test_missing_letter_edits_never_count_as_bad_switches(report):
    rows = [
        {
            "age": 15000,
            "split": s,
            "source": src,
            "target": tgt,
            "basis": basis,
            "measured": False,
            "screen": False,
            "bounds": False,
        }
        for s in report.LETTERS
        for src, tgt, basis in report.comparisons(s)
    ]
    report.qualify(rows)
    assert all(r["status"] == "untested" and "wins" not in r for r in rows)


def test_supplement_needs_both_local_splits_and_no_previous_transfer(report):
    from experiments.regular_transfer import plan

    rows = [
        {
            "source": src,
            "target": tgt,
            "split": split,
            "basis": mode,
            "required_locals": True,
            "measured": False,
        }
        for src, tgt in [("en", "fr"), ("fr", "en")]
        for split in report.SPLITS
        for mode in ("native", "mapped")
    ]
    table = pd.DataFrame(rows)
    assert plan(table) == ["native", "mapped"]
    table.loc[0, "required_locals"] = False
    assert plan(table) == ["mapped"]
    table.loc[table.basis == "mapped", "measured"] = True
    assert plan(table) == []
    with pytest.raises(ValueError):
        plan(table.iloc[1:])
