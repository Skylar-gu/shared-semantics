"""Metrics for pre-matched counterfactual predictions, with world-clustered gaps."""

from collections import defaultdict

import numpy as np


def eligible(row):
    """donor_ok requires both clean donor variants to have been scored correctly."""
    return row["clean"] == row["gold"] and row["donor_ok"]


def changed(row):
    return row["gold"] != row["cf_gold"]


def metrics(rows):
    """Score one condition. Use null, not zero, when a denominator is empty."""
    rows = list(rows)
    targets = [r for r in rows if changed(r)]
    valid = [r for r in targets if eligible(r)]
    controls = [r for r in rows if not changed(r) and r.get("control_valid", True)]
    clean_controls = [r for r in controls if eligible(r)]

    def rate(group, label):
        return sum(r["pred"] == r[label] for r in group) / len(group) if group else None

    return {
        "n": len(rows),
        "n_worlds": len({r["world_id"] for r in rows}),
        "n_changed": len(targets),
        "n_eligible": len(valid),
        "n_eligible_worlds": len({r["world_id"] for r in valid}),
        "iia": rate(valid, "cf_gold"),
        "iia_unconditional": rate(targets, "cf_gold"),
        "n_controls": len(controls),
        "n_vacuous": len(rows) - len(targets) - len(controls),
        "specificity": rate(controls, "clean"),
        "control_accuracy": rate(controls, "gold"),
        "n_eligible_controls": len(clean_controls),
        "specificity_clean": rate(clean_controls, "clean"),
    }


def paired_gap(within, cross, *, seed=0, draws=2000, conditioned=True):
    """Bootstrap matched changed cases. Each pair_id identifies one recipient query/edit.

    Resample entire worlds with replacement, computing row-weighted means.
    Fail on missing or duplicate matches rather than silently dropping records.
    """

    def index(rows):
        out = {}
        for r in rows:
            key = r["pair_id"]
            if key in out:
                raise ValueError(f"Duplicate recipient pair {key}")
            out[key] = r
        return out

    a, b = index(within), index(cross)
    if a.keys() != b.keys():
        raise ValueError("Missing matched recipient")
    groups = defaultdict(lambda: np.zeros(3))
    total = 0
    for key in sorted(a):
        u, v = a[key], b[key]
        if any(u[k] != v[k] for k in ("world_id", "clean", "gold", "cf_gold")):
            raise ValueError("Mismatched recipient or counterfactual")
        if not changed(u):
            continue
        total += 1
        if conditioned and not (eligible(u) and eligible(v)):
            continue
        groups[u["world_id"]] += [
            u["pred"] == u["cf_gold"],
            v["pred"] == v["cf_gold"],
            1,
        ]
    result = {"n_changed": total, "n_worlds": len(groups), "conditioned": conditioned}
    if not groups:
        return dict(
            result, n=0, within=None, cross=None, gap=None, ci95=None, upper95=None
        )
    sums = np.stack(list(groups.values()))
    first, second, n = sums.sum(axis=0)
    result.update(
        n=int(n),
        within=float(first / n),
        cross=float(second / n),
        gap=float((first - second) / n),
    )
    if len(groups) < 2:
        return dict(result, ci95=None, upper95=None)
    rng = np.random.default_rng(seed)
    gaps = np.empty(draws)
    for i in range(draws):
        sample = rng.integers(len(groups), size=len(groups))
        left, right, count = sums[sample].sum(axis=0)
        gaps[i] = (left - right) / count
    return dict(
        result,
        ci95=np.quantile(gaps, [0.025, 0.975]).tolist(),
        upper95=float(np.quantile(gaps, 0.95)),
    )
