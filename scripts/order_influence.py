"""Exploratory checks of the margin association and directional asymmetry."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from box_control_report import FORMS, read
from order_residuals import LANGS
from scipy.stats import spearmanr


def historical(root):
    tables = []
    for l in LANGS:
        folder = root / l
        read(folder)  # Verify answer keys, paired IDs and physical choices.
        worlds = json.loads((folder / "panel.json").read_text())[0]
        arms = {}
        for arm in ("clean", "fixed"):
            scores = json.loads((folder / (arm + ".json")).read_text())
            values = {}
            for s in scores:
                if s["query"] != "unrelated":
                    continue
                k = s["codes"].index(s["gold"])
                x = s["logits"]
                values[s["world_id"], s["visible"]] = x[k] - max(x[:k] + x[k + 1 :])
            arms[arm] = values
        for w in worlds:
            for v in (0, 1):
                a, b = (d[w["world_id"], v] for d in arms.values())
                tables.append(
                    {
                        "language": l,
                        "layout": int(w["parent"][-3:]),
                        "form": w["form"],
                        "shared": w["factors"]["shared"],
                        "visible": v,
                        "delta": b - a,
                        "correct": a > 0,
                        "edited_correct": b > 0,
                    }
                )
    return pd.DataFrame(tables)


def influence(df, name):
    wide = df.pivot_table(
        index=["layout", "shared", "visible"], columns="language", values="delta"
    )

    def center(d):
        return d - d.groupby(
            [d.index.get_level_values("layout") // 6, "shared", "visible"]
        ).transform("mean")

    x = center(wide)
    idx = wide.index.get_level_values("layout")
    leave = np.stack([center(wide[idx != i]).corr().to_numpy() for i in idx.unique()])
    banks = np.stack(
        [x[idx // 24 != i].corr().to_numpy() for i in (idx // 24).unique()]
    )
    assert tuple(wide.columns) == LANGS
    for i, j in combinations(range(3), 2):
        a, b = LANGS[i], LANGS[j]
        yield {
            "data": name,
            "pair": a + "-" + b,
            "r": x[a].corr(x[b]),
            "spearman": spearmanr(x[a], x[b]).statistic,
            "layout_low": leave[:, i, j].min(),
            "layout_high": leave[:, i, j].max(),
            "bank_low": banks[:, i, j].min(),
            "bank_high": banks[:, i, j].max(),
        }


def directional(df, name):
    for l in LANGS:
        d = df[(df.language == l) & df.shared]
        groups = (
            d.groupby(["layout", "visible"])[["correct", "edited_correct"]]
            .mean()
            .unstack()
        )
        assert len(groups) == 48
        clean = groups["correct"]
        effect = groups["edited_correct"] - clean
        diff = effect[0] - effect[1]
        draws = np.random.default_rng(147).multinomial(48, [1 / 48] * 48, 5000)
        low, high = np.quantile(draws @ diff.to_numpy() / 48, [0.025, 0.975])
        yield {
            "data": name,
            "lang": l,
            "n": len(d) // 2,
            "natural": (clean[1] - clean[0]).mean(),
            "add": effect[0].mean(),
            "remove": effect[1].mean(),
            "contrast": diff.mean(),
            "lo": low,
            "hi": high,
        }


def mismatch(data):
    d = data[data.form.isin(["base", "order", "letters"])].pivot(
        index=["layout", "shared", "visible"],
        columns=["language", "form"],
        values="delta",
    )
    if len(d) != 192 or d.isna().any().any():
        raise ValueError("Incomplete paired comparisons")
    x = d - d.groupby(
        [d.index.get_level_values("layout") // 6, "shared", "visible"]
    ).transform("mean")
    for a in LANGS:
        for b in LANGS:
            yield {
                "original": a,
                "comparison": b,
                **{
                    form: x[a, "base"].corr(x[b, form])
                    for form in ("base", "letters", "order")
                },
            }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--archive", type=Path, default=Path("runs/box-controls-jan01-v1"))
    args = p.parse_args()
    df = pd.read_csv(args.out / "cases.csv")
    old = historical(args.archive)
    sets = {
        "common": df[df.arm == "common"],
        "archive_orders": old[old.form.isin(["base", "order"])],
        "archive_letters": old[old.form == "letters"],
        "archive_all": old[old.form.isin(FORMS)],
    }
    for key, fn in [("influence", influence), ("directions", directional)]:
        result = pd.DataFrame([r for name, d in sets.items() for r in fn(d, name)])
        result.to_csv(args.out / (key + ".csv"), index=False)
        print(result.round(3).to_string(index=False))
    pd.DataFrame(mismatch(old)).to_csv(args.out / "mismatch.csv", index=False)
