"""Matched development comparison of two rank-one preservation objectives."""

import argparse
import json
from pathlib import Path

from shared_computation.selectivity_report import Bootstrap, load_arms, validate


def compare(original, changed):
    p = validate(original)
    if p != validate(changed):
        raise ValueError("Different donors")
    a = original["trained"]
    b = changed["trained"]
    for k in a:
        if any(
            a[k][z] != b[k][z]
            for z in ("render_id", "gold", "cf_gold", "clean", "donor_ok")
        ):
            raise ValueError("Unmatched data")
    bootstrap = Bootstrap(p, 5000, 30)

    def values(rows, metric):
        def val(group, r):
            w, v, q = r["key"]
            if metric == "joint":
                return int(
                    group[w, v, "observer"]["pred"]
                    == group[w, v, "observer"]["cf_gold"]
                    and all(
                        group[w, v, c]["pred"] == group[w, v, c]["clean"]
                        for c in ("mover", "unrelated", "physical")
                    )
                )
            return int(
                group[w, v, q]["pred"]
                == group[w, v, q]["cf_gold" if metric == "target" else "clean"]
            )

        x = bootstrap.estimate(rows, lambda r: val(a, r))
        y = bootstrap.estimate(rows, lambda r: val(b, r))
        diff = bootstrap.estimate(rows, lambda r: val(b, r) - val(a, r))
        return {"first": x, "protected": y, "difference": diff}

    selected = [
        dict(r, key=k)
        for k, r in a.items()
        if r["query"] == "observer" and r["donor_ok"] and r["clean"] == r["gold"]
    ]
    result = {"joint": values(selected, "joint"), "target": values(selected, "target")}
    for q in ["unrelated", "physical", "mover"]:
        result[q] = values(
            [dict(r, key=k) for k, r in a.items() if r["query"] == q], "stable"
        )
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("first", type=Path)
    parser.add_argument("protected", type=Path)
    args = parser.parse_args()
    output = {}
    for l in ["en", "fr", "zh"]:
        left, right = [root / l for root in [args.first, args.protected]]
        fits = [
            json.loads((folder / "fit.json").read_text()) for folder in (left, right)
        ]
        if any(
            fits[0][key] != fits[1][key]
            for key in [
                "fit_hash",
                "config",
                "language",
                "layer",
                "rank",
                "sites",
                "seed",
            ]
        ):
            raise ValueError("Incompatible fits")
        output[l] = compare(load_arms(left / "eval"), load_arms(right / "eval"))
    print(json.dumps(output, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
