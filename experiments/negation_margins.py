"""Decompose shifts in observer scores using both saved negation runs."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.audit_negation import digest, read, records


def collect(folder, dev, lang, rotation):
    cases = {(r["world_id"], r["visible"]): r for r in dev if r["query"] == "observer"}
    assert len(cases) == 112
    lookup = {
        (r["render_id"], r["arm"]): r
        for r in records(folder, lang, 4 if rotation else 14)
    }
    arms = sorted({arm for _, arm in lookup})
    for (world, seen), r in cases.items():
        other = cases[world, not seen]
        assert other["codes"] == r["codes"] and r["gold"] != other["gold"]
        base = r["codes"].index(r["gold"])
        target = r["codes"].index(other["gold"])
        third = 3 - base - target
        order = [base, target, third]
        key = r["render_id"]
        clean = np.array(lookup[key, "clean"]["logits"])[order]
        if clean[0] <= max(clean[1:]):
            continue
        for arm in arms:
            rec = lookup[key, arm]
            z = np.array(rec["logits"])[order]
            assert z[order.index(r["codes"].index(rec["pred"]))] == z.max()
            outcome = (
                ("base", "target", "third")[z.argmax()]
                if (z == z.max()).sum() == 1
                else "tie"
            )
            unrestricted = (
                ("base", "target", "third")[
                    order.index(r["code_ids"].index(rec["top"]))
                ]
                if rec["top"] in r["code_ids"]
                else "outside"
            )
            before = clean[1] - clean[0]
            after = z[1] - z[0]
            delta = z - clean
            yield {
                "language": lang,
                "world": world,
                "direction": "remove" if seen else "add",
                "cluster": r["cluster"],
                "arm": arm,
                "choice": outcome,
                "unrestricted": unrestricted,
                "before": before,
                "after": after,
                "gain": after - before,
                "target_vs_third": delta[1] - delta[2],
                "base_vs_third": delta[0] - delta[2],
                "second_before": clean[1] > clean[2],
                "second_after": z[1] > z[2],
                "target_beats_base": after > 0,
            }


def summary(g):
    assert np.allclose(g.gain, g.target_vs_third - g.base_vs_third)
    return {
        "n": len(g),
        "before": g.before.mean(),
        "after": g.after.mean(),
        "mean_gain": g.gain.mean(),
        "median_gain": g.gain.median(),
        "min_gain": g.gain.min(),
        "max_gain": g.gain.max(),
        "toward": (g.gain > 0).sum(),
        "away": (g.gain < 0).sum(),
        "unchanged": (g.gain == 0).sum(),
        "target_vs_third": g.target_vs_third.mean(),
        "base_vs_third": g.base_vs_third.mean(),
        "target_over_third_before": g.second_before.sum(),
        "target_over_third_after": g.second_after.sum(),
        "target_over_base": g.target_beats_base.sum(),
        **{k: g.choice.eq(k).sum() for k in ("base", "target", "third", "tie")},
        "top_disagrees": g.choice.ne(g.unrestricted).sum(),
    }


def paired(g, a, b):
    # Resample the same linked histories for both arms. Average control seeds first.
    pivot = g.pivot(index=["cluster", "world"], columns="arm", values="gain")
    diff = pivot[a] - pivot[b].mean(axis=1)
    groups = (
        diff.groupby(level=0).agg(["sum", "count"]).reindex(range(28), fill_value=0)
    )
    draws = np.random.default_rng(30).integers(28, size=(5000, 28))
    value, n = groups.to_numpy()[draws].sum(1).T
    lo, hi = np.quantile(value / n, [0.025, 0.975])
    return {
        "arm": a,
        "comparison": b[0].split("_31")[0],
        "draws": len(b),
        "n": len(diff),
        "arm_gain": pivot[a].mean(),
        "control_gain": pivot[b].mean(axis=1).mean(),
        "gap": diff.mean(),
        "lo": lo,
        "hi": hi,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--main", type=Path, default=Path("runs/negation-v1"))
    parser.add_argument(
        "--rotations", type=Path, default=Path("runs/negation-rotations-v1")
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    dev = read(args.main / "panels.json")["dev"]
    results = []
    changes = []
    for rotation, folder in [(False, args.main), (True, args.rotations)]:
        manifest = read(folder / "manifest.json")
        assert digest(manifest) == read(folder / "status.json")["manifest"]
        panel = (
            {
                l: [r for r in rows if r["query"] == "observer"]
                for l, rows in dev.items()
            }
            if rotation
            else dev
        )
        assert digest(panel) == manifest["dev"]
        df = pd.DataFrame(
            row for l, data in dev.items() for row in collect(folder, data, l, rotation)
        )
        if not rotation:
            df.to_csv(args.out / "trials.csv", index=False)
            for (l, direction, arm), g in df.groupby(["language", "direction", "arm"]):
                h = {"language": l, "direction": direction, "arm": arm}
                results.append({**h, "subset": "eligible", **summary(g)})
                if arm == "minus_mean":
                    results.append(
                        {**h, "subset": "retained", **summary(g[g.choice == "base"])}
                    )
        for (l, direction), g in df.groupby(["language", "direction"]):
            if rotation:
                compare = [
                    (a, [f"{b}_{i}" for i in range(31, 39)])
                    for a, b in [
                        ("minus_mean", "angle"),
                        ("minus_mean_scaled", "scaled"),
                        ("minus_mean", "random"),
                    ]
                ]
            else:
                compare = [
                    ("minus_mean", [k])
                    for k in (
                        "clean",
                        "seeing",
                        "random_difference",
                        "shorter_seeing",
                        "angle_control",
                    )
                ]
            for a, b in compare:
                changes.append(
                    {
                        "language": l,
                        "direction": direction,
                        "run": folder.name,
                        **paired(g, a, b),
                    }
                )
    x = pd.DataFrame(results)
    x.to_csv(args.out / "margins.csv", index=False)
    pd.DataFrame(changes).to_csv(args.out / "comparisons.csv", index=False)
    print(x.query("arm=='minus_mean'").round(2).to_string(index=False))


if __name__ == "__main__":
    main()
