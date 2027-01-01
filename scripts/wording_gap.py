"""Estimate paired intervention differences on original and alternate wording."""

import argparse
import json
from pathlib import Path

import numpy as np
from transfer_checks import read

from shared_computation.selectivity_report import Bootstrap, correct, hit, stable


def analyze(folder):
    templates = ["eval", "paraphrase"]
    data = {
        t: {a: read(folder / t, a) for a in ("trained", "full", "random")}
        for t in templates
    }
    reference = data["eval"]["trained"]
    for group in data.values():
        for rows in group.values():
            if rows.keys() != reference.keys() or any(
                any(r[k] != reference[key][k] for k in ("gold", "cf_gold", "donor"))
                for key, r in rows.items()
            ):
                raise ValueError("Conditions do not cover the same edits")
    partner = {w: r["donor"] for (w, v, q), r in reference.items()}
    if not all(d != w and partner[d] == w for w, d in partner.items()):
        raise ValueError("Unmatched donors")
    estimate = Bootstrap(partner, 5000, 30).estimate
    target = [
        dict(r, key=key) for key, r in reference.items() if r["query"] == "observer"
    ]
    common = [
        r
        for r in target
        if all(
            correct(data[t]["trained"][r["key"]])
            and data[t]["trained"][r["key"]]["donor_ok"]
            for t in templates
        )
    ]

    def outcome(t, a, row, joint=False):
        w, v, _ = row["key"]
        arm = data[t][a]
        return int(
            hit(arm[row["key"]])
            and (
                not joint
                or all(stable(arm[w, v, q]) for q in ["mover", "physical", "unrelated"])
            )
        )

    stats = {}
    for arm in ["trained", "full", "random"]:

        def drop(r, arm=arm):
            return outcome("eval", arm, r) - outcome("paraphrase", arm, r)

        stats[arm] = {"paired_drop": estimate(common, drop)}
        for t in templates:

            def acc(r, t=t, arm=arm):
                return outcome(t, arm, r)

            def joint(r, t=t, arm=arm):
                return outcome(t, arm, r, True)

            rows = [data[t][arm][r["key"]] for r in common]
            stats[arm][t] = {
                "iia": estimate(common, acc),
                "joint": estimate(common, joint),
                "mean_norm": float(np.mean([r["patch_norm"] for r in rows]))
                if rows
                else None,
                "mean_margin_shift": float(np.mean([r["margin_shift"] for r in rows]))
                if rows
                else None,
            }

    def excess(r):
        return sum(
            sign * (outcome(t, "trained", r) - outcome(t, "full", r))
            for t, sign in zip(templates, [1, -1])
        )

    stats["excess_drop"] = estimate(common, excess)
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            {l: analyze(args.run / l) for l in ["en", "fr", "zh"]},
            indent=2,
            allow_nan=False,
        )
    )
