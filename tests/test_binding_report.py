from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def report(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import french_binding_report

    return french_binding_report


def test_paired_turnover_and_block_uncertainty(report):
    grid = pd.DataFrame(product(range(48), *[(False, True)] * 5), columns=report.KEY)
    grid["changed"] = grid.shared ^ grid.visible
    draws = np.eye(48) * 48
    result = report.paired(
        grid.sample(frac=1, random_state=10), "shared", "changed", draws
    )
    assert result["off"] == result["on"] == 384
    assert result["appears"] == result["disappears"] == 384
    assert result["persists"] == 0 and result["difference"] == 0
    grid["changed"] = grid.shared & (grid.parent < 12)
    result = report.paired(grid, "shared", "changed", draws)
    assert result["difference"] == 0.25
    assert result["low"] == 0 and result["high"] == 1
    with pytest.raises(ValueError, match="Incomplete"):
        report.paired(grid.iloc[1:], "shared", "changed", draws)


def test_same_change_different_letter_and_tied_prediction(report):
    rows = pd.DataFrame(
        {"clean": ["S"] * 4, "clean_margin": [2.0] * 4, "natural": ["T"] * 4}
    )
    for arm in report.EDITS:
        rows[arm] = ["S", "T", "T", "S"]
        rows[arm + "_margin"] = [1.0, -2.0, -2.0, 0.0]
    rows.loc[0, "en"] = "T"
    rows.loc[0, "en_margin"] = -1.0
    rows.loc[1, "zh"] = "U"
    rows.loc[2, "zh_margin"] = -4.0
    z = report.annotate(rows)
    assert z.any_change.tolist() == [True, True, True, False]
    assert z.common_change.tolist() == [False, False, True, False]
    assert z.donor_disagree.tolist() == [True, True, False, False]
    assert z.margin_spread.tolist() == [2, 0, 2, 0]
    assert z.fr_loss.sum() == 3 and z.fr_change.sum() == 2


def test_followup_holds_all_other_dimensions_fixed(report):
    grid = pd.DataFrame(product([48], *[(False, True)] * 5), columns=report.KEY)
    grid["anchor"] = ~(grid.moved | grid.stationary | grid.observer) & grid.shared
    for field in ("clean", "natural", "control_gold"):
        grid[field] = "A"
    grid["origin"] = "B"
    for arm in (*report.DONORS, "fixed"):
        grid[arm] = np.where(grid.stationary, "A", "B")
    grid["fr_change"] = grid["common_change"] = ~grid.stationary
    grid["donor_disagree"] = False
    grid["tie_free"] = True
    grid["world_id"] = grid.index
    result = report.original_followup(grid)
    assert len(result) == 10 and result.changed_at_baseline.all()
    assert result.loc[~result.same_transition, "factor"].tolist() == ["stationary"] * 2
    assert result.loc[result.factor == "shared", "world_id"].tolist() == [0, 1]
