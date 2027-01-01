"""Recompute random direction controls from the saved edits and logits."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scripts.audit_negation import digest, read, records


def unit(x):
    return x / np.linalg.norm(x)


def audit(folder, parent, l, rows):
    orig = {r["render_id"]: r for r in rows}
    keys = list(orig)
    lookup = {(r["arm"], r["render_id"]): r for r in records(folder, l, 4)}
    assert len(lookup) == 112 * 28
    main = {(r["arm"], r["render_id"]): r for r in records(parent, l, 14)}
    edits = {
        k: t.double().numpy().ravel()
        for k, t in torch.load(
            folder / f"{l}-vectors.pt", map_location="cpu", weights_only=True
        ).items()
    }
    bank = (
        torch.load(parent / f"{l}-states.pt", map_location="cpu", weights_only=True)
        .double()
        .mean(1)
        .flatten(2)
        .numpy()
    )
    seeing = edits["seeing"]
    truth = edits["minus_mean"]
    for seed in range(31, 39):
        rng = np.random.default_rng(seed)
        words = []
        for pol in range(2):
            for start in range(0, 32, 8):
                idx = rng.permutation(8) + start
                words.extend(bank[idx[::2], pol] - bank[idx[1::2], pol])
        np.testing.assert_allclose(
            unit(edits[f"random_{seed}"]), unit(np.mean(words, 0)), atol=1e-6
        )
        for label, target in [("angle", truth), ("scaled", edits["minus_mean_scaled"])]:
            v = edits[f"{label}_{seed}"]
            np.testing.assert_allclose(
                np.linalg.norm(v), np.linalg.norm(target), rtol=1e-5
            )
            np.testing.assert_allclose(
                unit(v) @ unit(seeing), unit(target) @ unit(seeing), atol=1e-5
            )
    y = np.array([r["codes"].index(r["gold"]) for r in rows])
    assert np.all(y != y[np.arange(len(y)) ^ 1])
    v = np.array([r["visible"] for r in rows])
    assert np.array_equal(v, np.tile([False, True], 56))
    assert all(rows[i]["world_id"] == rows[i + 1]["world_id"] for i in range(0, 112, 2))
    clean = np.array([lookup["clean", k]["logits"] for k in keys])
    ok = (clean.argmax(1) == y) & (np.sum(clean == clean.max(1, keepdims=True), 1) == 1)
    wins = {}
    result = []
    for arm, vec in edits.items():
        z = np.array([lookup[arm, k]["logits"] for k in keys])
        for i, k in enumerate(keys):
            r = lookup[arm, k]
            assert r["pred"] == orig[k]["codes"][z[i].argmax()]
            assert abs(np.linalg.norm(vec) - r["norm"]) < 0.05 * max(
                1, np.linalg.norm(vec)
            )
        win = (
            ok
            & (z.argmax(1) == y[np.arange(len(y)) ^ 1])
            & (np.sum(z == z.max(1, keepdims=True), 1) == 1)
        )
        wins[arm] = win
        if (arm, keys[0]) in main:
            label = arm
            seed = 0
            changed = sum(lookup[arm, k]["pred"] != main[arm, k]["pred"] for k in keys)
        else:
            label, seed = arm.rsplit("_", 1)
            changed = None
        result.append(
            {
                "language": l,
                "arm": label,
                "seed": int(seed),
                "eligible": ok.sum(),
                "strict": win.sum(),
                "add": win[~v].sum(),
                "add_n": ok[~v].sum(),
                "remove": win[v].sum(),
                "remove_n": ok[v].sum(),
                "changed_from_main": changed,
            }
        )
    paired = []
    draws = np.random.default_rng(30).integers(28, size=(5000, 28))
    assert np.array_equal([r["cluster"] for r in rows], np.repeat(np.arange(28), 4))
    for control, test in [("angle", "minus_mean"), ("scaled", "minus_mean_scaled")]:
        avg = np.mean([wins[f"{control}_{seed}"] for seed in range(31, 39)], axis=0)
        delta = avg - wins[test]

        def totals(x):
            return x.reshape(28, 4).sum(1)[draws].sum(1)

        lo, hi = np.quantile(totals(delta) / totals(ok), [0.025, 0.975])
        paired.append(
            {
                "language": l,
                "test": test,
                "n": ok.sum(),
                "target": wins[test].sum(),
                "rotation": avg.sum(),
                "gap": delta.sum() / ok.sum(),
                "lo": lo,
                "hi": hi,
            }
        )
    return result, paired


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--parent", type=Path, default=Path("runs/negation-v1"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    manifest = read(args.folder / "manifest.json")
    status = read(args.folder / "status.json")
    assert (
        status["manifest"] == digest(manifest)
        and status["complete"]
        and status["rows"] == 9408
    )
    assert digest(read(args.parent / "manifest.json")) == manifest["parent"]
    rows = {
        l: [r for r in data if r["query"] == "observer"]
        for l, data in read(args.parent / "panels.json")["dev"].items()
    }
    assert digest(rows) == manifest["dev"]
    results = [audit(args.folder, args.parent, l, rows[l]) for l in rows]
    df = pd.DataFrame([r for data, _ in results for r in data])
    paired = pd.DataFrame([p for _, data in results for p in data])
    args.out.mkdir(exist_ok=True, parents=True)
    paired.to_csv(args.out / "rotation-gaps.csv", index=False)
    print(paired.round(3).to_string(index=False))
    df.to_csv(args.out / "rotations.csv", index=False)
    print(
        df.groupby(["language", "arm"])
        .agg(
            n=("eligible", "first"),
            mean=("strict", "mean"),
            low=("strict", "min"),
            high=("strict", "max"),
            add=("add", "mean"),
            remove=("remove", "mean"),
            drift=("changed_from_main", "first"),
        )
        .to_string()
    )


if __name__ == "__main__":
    main()
