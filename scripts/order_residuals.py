"""Measure case alignment beyond shared story factors, preserving both access states."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

LANGS = ("en", "fr", "zh")


def triplets(frame):
    # The seed-147 generator uses one block per bank, mover, and moved object.
    ref = frame[["layout", "shared"]].drop_duplicates().sort_values("layout")
    if list(ref.layout) != list(range(96)):
        raise ValueError("Missing or inconsistent layout")
    ix = np.array(
        [g.layout.to_numpy() for _, g in ref.groupby([ref.layout // 6, "shared"])]
    )
    if ix.shape != (32, 3):
        raise ValueError("Expected balanced destination occupancy")
    return ix


def holm(p):
    idx = np.argsort(p)
    out = np.empty_like(p, dtype=float)
    out[idx] = np.minimum(
        1, np.maximum.accumulate(np.asarray(p)[idx] * np.arange(len(p), 0, -1))
    )
    return out


def residuals(frame):
    ix = triplets(frame)
    shuffled = np.random.default_rng(147).random((5000, 32, 3)).argsort(-1)
    output = []
    for measure in ("changed", "delta"):
        values = {}
        for language in LANGS:
            subset = frame[frame.language == language]
            groups = subset.groupby(["layout", "visible"])[measure]
            if (
                len(groups) != 192
                or not (groups.size() == 6).all()
                or subset.duplicated(["layout", "order", "visible"]).any()
            ):
                raise ValueError("Incomplete six-order multiset")
            raw = groups.mean().to_numpy().reshape(96, 2)[ix]
            residual = raw - raw.mean(axis=1, keepdims=True)
            if np.linalg.norm(residual) == 0:
                raise ValueError("No residual variation")
            values[language] = residual / np.linalg.norm(residual)
        for l, h in combinations(LANGS, 2):
            x, y = values[l], values[h]
            seen = (x * y).sum()
            permuted = y[np.arange(32)[None, :, None], shuffled, :]
            null = (permuted * x).sum((1, 2, 3))
            lo, hi = np.quantile(null, [0.025, 0.975])
            output.append(
                {
                    "measure": measure,
                    "pair": l + "-" + h,
                    "r": seen,
                    "null_low": lo,
                    "null_high": hi,
                    "p": (1 + (null >= seen - 1e-12).sum()) / (1 + len(null)),
                }
            )
    df = pd.DataFrame(output)
    df["holm"] = holm(df.p.to_numpy())
    return df


def breakdown(frame):
    d = frame.copy()
    valid = d.changed & ~d.tied
    d["loss"] = valid & d.correct & ~d.edited_correct
    d["repair"] = valid & ~d.correct & d.edited_correct
    d["other"] = valid & ~d.correct & ~d.edited_correct
    d["changed_tie"] = d.changed & d.tied
    d["n"] = 1
    cols = [
        "n",
        "correct",
        "edited_correct",
        "changed",
        "loss",
        "repair",
        "other",
        "changed_tie",
        "joint",
        "counter",
    ]
    assert (d.changed == d[cols[4:8]].sum(axis=1)).all()
    return d.groupby(["arm", "language", "shared", "visible"])[cols].sum()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    folder = p.parse_args().out
    df = pd.read_csv(folder / "cases.csv")
    residuals(df[df.arm == "common"]).to_csv(folder / "alignment.csv", index=False)
    breakdown(df).to_csv(folder / "outcomes.csv")
