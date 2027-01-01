"""Recompute paired effects from the four saved residual coordinates."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def recount(folder):
    fixed = torch.load(
        "runs/common-donor/coordinates.pt", weights_only=True, map_location="cpu"
    )["fixed"].numpy()
    rows = [
        r for p in sorted(folder.glob("??-*.json")) for r in json.loads(p.read_text())
    ]
    assert len(rows) == len({r["render_id"] for r in rows}) == 2352
    for r in rows:
        assert r["pred"] == r["codes"][np.argmax(r["logits"])]
        assert r["correct"] == (r["pred"] == r["gold"])
        assert (
            abs(r["projection"] - np.dot(r["z"], fixed) / np.dot(fixed, fixed)) < 1e-5
        )
    results = []
    for lang in ("en", "fr", "zh"):
        data = {
            (r["world_id"], r["form"], r["positive"], r["visible"]): r
            for r in rows
            if r["language"] == lang
        }
        ids = sorted({w for w, *_ in data})
        assert len(ids) == 56
        for w in ids:
            for v in (False, True):
                assert (
                    len(
                        {r["gold"] for k, r in data.items() if k[0] == w and k[-1] == v}
                    )
                    == 1
                )
            assert (
                data[w, "original", None, False]["gold"]
                != data[w, "original", None, True]["gold"]
            )
        for form in ("original", "lexical", "reversed", "before", "after"):
            for variable in (
                ["access"]
                if form in ("original", "lexical", "reversed")
                else ["access", "preference"]
            ):
                for held in (
                    [None]
                    if form in ("original", "lexical", "reversed")
                    else [False, True]
                ):
                    positive, negative = [
                        [
                            data[
                                (w, form, held, v)
                                if variable == "access"
                                else (w, form, v, held)
                            ]
                            for w in ids
                        ]
                        for v in (True, False)
                    ]
                    diff = np.array([r["z"] for r in positive]) - np.array(
                        [r["z"] for r in negative]
                    )
                    delta = diff @ fixed / (fixed @ fixed)
                    lo, hi = np.quantile(
                        np.random.default_rng(30).choice(delta, (10000, 56)).mean(1),
                        [0.025, 0.975],
                    )
                    results.append(
                        {
                            "language": lang,
                            "form": form,
                            "variable": variable,
                            "held": held,
                            "pairs": 56,
                            "changed": 56 if variable == "access" else 0,
                            "mean": delta.mean(),
                            "lo": lo,
                            "hi": hi,
                            "positive": (delta > 0).sum(),
                            "both": sum(
                                a["correct"] and b["correct"]
                                for a, b in zip(positive, negative, strict=True)
                            ),
                            "prediction_changed": sum(
                                a["pred"] != b["pred"]
                                for a, b in zip(positive, negative, strict=True)
                            ),
                            "outside": np.mean(
                                [r["outside"] for r in positive + negative]
                            ),
                            **{f"site{i}": x for i, x in enumerate(diff.mean(0))},
                            **{
                                f"site{i}_positive": n
                                for i, n in enumerate((diff > 0).sum(0))
                            },
                        }
                    )
    return pd.DataFrame(results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    folder = parser.parse_args().folder
    result = recount(folder)
    result.to_csv(folder / "contrasts.csv", index=False)
    print(result.iloc[:, :12].round(3).to_string(index=False))
