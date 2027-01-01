"""Recompute verb contrasts from independent forward states; compare random differences."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from shared_computation.cli import digest


def unit(x):
    length = np.linalg.norm(x, axis=-1, keepdims=True)
    if np.any(length <= 1e-10):
        raise ValueError("Degenerate direction")
    return x / length


def cos(x, y):
    return np.sum(unit(x) * unit(y), axis=-1)


def nulls(bank, target, mode):
    """Compute 5,000 null means through the Gram matrix to avoid huge allocations."""
    rng = np.random.default_rng(30)
    if mode == "sign":
        x = bank[:, 1] - bank[:, 0]
        blocks = 4
    else:
        x = bank.transpose(1, 0, 2).reshape(64, -1)
        blocks = 8
    # In each group put four random items on each side. In the word null this
    # equals subtracting four pairs without replacement, separately by polarity.
    ids = rng.random((5000, blocks, 8)).argsort(-1).argsort(-1)
    weights = np.where(ids < 4, 1.0, -1.0).reshape(5000, -1)
    gram = x @ x.T
    result = (weights @ (x @ unit(target))) / np.sqrt(
        ((weights @ gram) * weights).sum(1)
    )
    return {
        f"{mode}_{key}": val
        for key, val in zip(
            ["lo", "hi", "mean", "abs"],
            [*np.quantile(result, [0.025, 0.975]), result.mean(), abs(result).mean()],
            strict=True,
        )
    }


def analyze(folder, parent, lang, rows):
    states = (
        torch.load(folder / f"{lang}-states.pt", map_location="cpu", weights_only=True)
        .double()
        .flatten(3)
        .numpy()
    )
    assert states.shape[:3] == (32, 8, 2)
    src = torch.load(parent / f"{lang}-fit.pt", map_location="cpu", weights_only=True)
    v = {k: t.double().numpy().reshape(64, 2, -1) for k, t in src.items()}
    edits = {
        k: t.flatten().double().numpy()
        for k, t in torch.load(
            folder / f"{lang}-vectors.pt", map_location="cpu", weights_only=True
        ).items()
    }
    assert len({r["world"] for r in rows}) == 8
    for i, r in enumerate(rows):
        assert (
            r["verb"] == i // 16
            and r["group"] == i // 128
            and r["positive"] == bool(i % 2)
        )
        assert r["world"] == rows[i % 16]["world"]
        a, b = rows[2 * (i // 2) : 2 * (i // 2) + 2]
        assert a["text"].rsplit(a["word"], 1) == b["text"].rsplit(b["word"], 1)
    results, words = [], []
    for flag in [False, True]:
        transform = unit if flag else np.asarray
        bank = transform(states).mean(1)
        d = bank[:, 1] - bank[:, 0]
        axis = d.mean(0)
        seeing, liking = [
            np.diff(transform(v[k]), axis=1).mean(0)[0]
            for k in ("seeing", "preference")
        ]
        rng = np.random.default_rng(30)
        idx = np.array(
            [
                [rng.permutation(8).reshape(4, 2) + 8 * g for g in range(4)]
                for _ in range(2)
            ]
        )
        random = np.array(
            [
                bank[i, s] - bank[j, s]
                for s, pairs in enumerate(idx)
                for i, j in pairs.reshape(-1, 2)
            ]
        )
        if not flag:
            for name, val in [
                ("seeing", seeing),
                ("negation", axis),
                ("random_difference", random.mean(0)),
            ]:
                np.testing.assert_allclose(unit(edits[name]), unit(val), atol=1e-6)
            for name, val in [("minus_liking", liking), ("minus_mean", axis)]:
                expected = seeing - unit(val) * (unit(val) @ seeing)
                np.testing.assert_allclose(expected, edits[name], atol=1e-5)
            outside = seeing - d.T @ np.linalg.solve(d @ d.T, d @ seeing)
            np.testing.assert_allclose(outside, edits["minus_span"], atol=1e-5)
            assert abs(cos(outside, d)).max() < 1e-6
            for name, ctrl in [
                ("minus_mean", "angle_control"),
                ("minus_span", "span_angle_control"),
            ]:
                np.testing.assert_allclose(
                    np.linalg.norm(edits[name]), np.linalg.norm(edits[ctrl]), rtol=1e-5
                )
                np.testing.assert_allclose(
                    cos(edits[name], seeing), cos(edits[ctrl], seeing), atol=1e-5
                )
        held = []
        for i in range(32):
            ref = d[np.arange(32) // 8 != i // 8].mean(0)
            held.append(cos(d[i], ref))
            words.append(
                {
                    "language": lang,
                    "unit_first": flag,
                    "group": i // 8,
                    "affirmative": rows[16 * i + 1]["word"],
                    "negative": rows[16 * i]["word"],
                    "vs_seeing": cos(d[i], seeing),
                    "vs_other_groups": held[-1],
                    "length": np.linalg.norm(d[i]),
                }
            )
        metrics = {
            "language": lang,
            "unit_first": flag,
            "mean_vs_seeing": cos(axis, seeing),
            "mean_vs_liking": cos(axis, liking),
            "like_vs_seeing": cos(liking, seeing),
            "held_group": np.mean(held),
            "held_min": min(held),
            "held_positive": int((np.array(held) > 0).sum()),
            "length": np.linalg.norm(axis),
            "seeing_length": np.linalg.norm(seeing),
            "remaining_fraction": np.sqrt(1 - cos(axis, seeing) ** 2),
            "single_verb_avg": cos(d, seeing).mean(),
            "random_single_avg": cos(random, seeing).mean(),
            "random_mean_vs_seeing": cos(random.mean(0), seeing),
            "random_single_abs": abs(cos(random, seeing)).mean(),
            "verb_pair_cos": (unit(d) @ unit(d).T)[np.triu_indices(32, 1)].mean(),
            "random_pair_cos": (unit(random) @ unit(random).T)[
                np.triu_indices(32, 1)
            ].mean(),
            **nulls(bank, seeing, "sign"),
            **nulls(bank, seeing, "word"),
        }
        results.append(metrics)
    return results, words


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--parent", type=Path, default=Path("runs/preference-edit-v2"))
    args = parser.parse_args()
    rows = json.loads((args.folder / "panels.json").read_text())["train"]
    assert (
        digest(rows) == json.loads((args.folder / "manifest.json").read_text())["train"]
    )
    scores = []
    words = []
    for lang in ("en", "fr", "zh"):
        s, w = analyze(args.folder, args.parent, lang, rows[lang])
        scores.extend(s)
        words.extend(w)
    args.out.mkdir(exist_ok=True, parents=True)
    df = pd.DataFrame(scores)
    df.to_csv(args.out / "geometry.csv", index=False)
    pd.DataFrame(words).to_csv(args.out / "verbs.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
