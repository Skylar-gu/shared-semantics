"""Cross intervention direction with full or projected donor norm."""

import argparse
import json
from pathlib import Path

import numpy as np
from transfer_checks import read

from shared_computation.selectivity_report import Bootstrap, correct, hit, stable


def summarize(standard, rescaled):
    arms = {
        "trained": read(standard, "trained"),
        "full": read(standard, "full"),
        "projected_large": read(rescaled, "projected_large"),
        "full_small": read(rescaled, "full_small"),
    }
    ref = arms["trained"]
    partner = {w: r["donor"] for (w, v, q), r in ref.items()}
    keys = {
        (w, v, q)
        for w in partner
        for v in [True, False]
        for q in ["observer", "physical", "mover", "unrelated"]
    }
    if not all(partner[d] == w and d != w for w, d in partner.items()):
        raise ValueError("Bad donor matching")
    estimate = Bootstrap(partner, 5000, 30).estimate
    target = [dict(row, key=k) for k, row in ref.items() if row["query"] == "observer"]
    common = [r for r in target if r["donor_ok"] and correct(r)]
    if not common:
        raise ValueError("No eligible observations")
    results = {}
    for name, rows in arms.items():
        if set(rows) != keys:
            raise ValueError("Missing prediction")
        norm_arm = "full" if name in ["full", "projected_large"] else "trained"
        for key, row in rows.items():
            if any(
                row[k] != ref[key][k]
                for k in ["render_id", "clean", "donor_ok", "gold", "cf_gold", "donor"]
            ):
                raise ValueError("Not matched")
            if not np.isclose(
                row["patch_norm"],
                arms[norm_arm][key]["patch_norm"],
                rtol=1e-5,
                atol=1e-6,
            ):
                raise ValueError("Norm mismatch")

        def joint(r, rows=rows):
            w, v, q = r["key"]
            return hit(rows[w, v, q]) and all(
                stable(rows[w, v, c]) for c in ["unrelated", "physical", "mover"]
            )

        results[name] = {
            "target": estimate(common, lambda r, rows=rows: hit(rows[r["key"]])),
            "joint": estimate(common, joint),
            "all": estimate(target, lambda r, rows=rows: hit(rows[r["key"]])),
            "preserved": {
                q: estimate([r for r in rows.values() if r["query"] == q], stable)
                for q in ["unrelated", "physical", "mover"]
            },
            "outside_mean": float(np.mean([r["outside"] for r in rows.values()])),
            "outside_max": max(r["outside"] for r in rows.values()),
        }
    ratio = [arms["full"][r["key"]]["patch_norm"] / r["patch_norm"] for r in target]
    results["scale_min_median_max"] = np.quantile(ratio, [0.0, 0.5, 1.0]).tolist()
    for x, y in [
        ("projected_large", "trained"),
        ("full", "projected_large"),
        ("full_small", "trained"),
        ("full", "full_small"),
    ]:
        results[x + "_minus_" + y] = estimate(
            common, lambda r, x=x, y=y: hit(arms[x][r["key"]]) - hit(arms[y][r["key"]])
        )
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protected", type=Path)
    parser.add_argument("equalized", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            {
                l: summarize(
                    args.protected / l / "paraphrase", args.equalized / l / "norm"
                )
                for l in ["en", "fr", "zh"]
            },
            indent=2,
            allow_nan=False,
        )
    )
