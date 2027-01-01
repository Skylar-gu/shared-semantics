import numpy as np
import pandas as pd
import torch

from experiments import series_report as report
from experiments import training_series as ts


def test_ridge_matches_direct_fit_and_does_not_depend_on_test_distribution():
    gen = torch.Generator().manual_seed(7)
    x = torch.randn(44, 12, generator=gen, dtype=torch.float64) + 3
    y = torch.randn(32, 3, generator=gen, dtype=torch.float64)
    z = x - x[:32].mean(0)
    z = z / z[:32].square().sum(1).mean().sqrt()
    expected = z[32:] @ torch.linalg.solve(
        z[:32].T @ z[:32] + 0.1 * torch.eye(12, dtype=z.dtype), z[:32].T @ y
    )
    torch.testing.assert_close(ts.ridge(x, 32, y), expected)
    x[-1] *= 4000
    torch.testing.assert_close(ts.ridge(x, 32, y)[:-1], expected[:-1])


def test_simultaneous_bands_and_both_clause_orders():
    records = []
    worlds = []
    for age in [210, 15000]:
        for layer, method in [(-1, "majority"), (7, "activation"), (7, "shuffled")]:
            passed = method == "activation"
            records.append(
                {
                    "age": age,
                    "source": "en",
                    "target": "fr",
                    "site": "story",
                    "label": "access",
                    "method": method,
                    "layer": layer,
                    "balanced_accuracy": 1 if passed else 0.5,
                    "both_correct": int(passed),
                    "n_last_positive": 96,
                    "n_last_negative": 96 if age == 15000 else 71,
                }
            )
            worlds.append(np.full(96, int(passed)))
    summary = report.bands(pd.DataFrame(records), np.stack(worlds))
    assert summary.point_screen.tolist() == [False, True]
    assert summary.low.eq(1).all() and summary.high.eq(1).all()
    assert summary.shuffled.eq(0).all()


def test_descriptive_runs_keep_reversals_and_terminal_only():
    rows = []
    for layer, states in [(7, [True, True, False]), (15, [False, False, True])]:
        for age, passed in zip([210, 4200, 15000], states, strict=True):
            rows.append(
                {
                    "source": "en",
                    "target": "fr",
                    "site": "story",
                    "label": "access",
                    "age": age,
                    "layer": layer,
                    "strict": passed,
                    "nominal": passed,
                    "relaxed": passed,
                }
            )
    records = [
        r
        for r in report.windows(pd.DataFrame(rows))
        if r["axis"] == "age" and r["cutoff"] == "nominal"
    ]
    assert records[0]["first_of_two"] == 210 and records[0]["later_misses"] == 1
    assert records[1]["first_of_two"] is None and records[1]["terminal_only"]
