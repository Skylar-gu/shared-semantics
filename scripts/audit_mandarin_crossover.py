"""Reconstruct the reciprocal swaps from the archived four-dimensional coordinates."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

PARENT = Path("runs/binding-zh-jan01-v1")
SOURCE = Path("runs/qwen-holdout-a100-v1")
DRAWS = np.random.default_rng(93).multinomial(48, [1 / 48] * 48, 5000)


def load(p):
    return json.loads(p.read_text())


def expected(en, zh, fixed):
    def norm(x):
        return np.linalg.norm(x, axis=1, keepdims=True)

    u = fixed / norm(fixed)
    result = {"en": en, "zh": zh}
    for a, b in (("en", "zh"), ("zh", "en")):
        x, y = result[a], result[b]
        result[f"{a}_{b}_length"] = x / norm(x) * norm(y)
        residual = x - u * (u * x).sum(1, keepdims=True)
        result[f"{a}_{b}_axis"] = residual + u * (u * y).sum(1, keepdims=True)
    return result


def audit(run):
    meta = load(run / "status.json")
    if not meta["complete"]:
        raise ValueError("Incomplete run")
    prompts = load(PARENT / "panel.json")[2][:384]
    reference = {
        a: load(PARENT / (a + ".json"))[:384] for a in ("clean", "en", "zh", "fixed")
    }
    requested = expected(
        *(np.array([r["shift"] for r in reference[a]]) for a in ("en", "zh", "fixed"))
    )
    ok = np.ones(96, dtype=bool)
    for lang in ("en", "fr", "zh"):
        donor = load(SOURCE / f"donor-{lang}-clean.json")
        for r in donor:
            j = int(r["world_id"][-3:])
            if j >= 48:
                ok[j - 48 :: 48] &= r["margin"] > 0
    codes = np.array([p["codes"] for p in prompts])
    labels = np.array([p["gold"] for p in prompts]).reshape(96, 2, 2)
    if (labels[:, 0, 0] == labels[:, 1, 0]).any() or not (
        labels[:, 0, 1] == labels[:, 1, 1]
    ).all():
        raise ValueError("Bad gold pairs")
    rows = []
    for arm in ("clean", *requested):
        path = run / (arm + ".json")
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta["hashes"][arm]:
            raise ValueError("Damaged shard")
        trial = load(path)
        if arm != "clean":
            np.testing.assert_allclose(
                np.array([r["shift"] for r in trial]),
                requested[arm],
                rtol=1e-4,
                atol=2e-4,
            )
        for p, r in zip(prompts, trial, strict=True):
            if p["render_id"] != r["render_id"] or (
                arm != "clean" and p["prompt_checksum"] != r["prompt_checksum"]
            ):
                raise ValueError("Prompt mismatch")
        logits = np.asarray([r["logits"] for r in trial])
        if not np.isfinite(logits).all():
            raise ValueError("Nonfinite scores")
        pred = codes[np.arange(384), logits.argmax(1)].reshape(96, 2, 2)
        tied = ((logits == logits.max(1, keepdims=True)).sum(1) > 1).reshape(96, 2, 2)
        np.testing.assert_array_equal(pred.ravel(), [r["pred"] for r in trial])
        if arm in reference:
            print(
                arm,
                "replay choices matched",
                sum(
                    a["pred"] == b["pred"]
                    for a, b in zip(trial, reference[arm], strict=True)
                ),
                "of 384",
            )
        if arm == "clean":
            clean = pred
            valid = (pred == labels) & ~tied
            print("Clean observer pairs", valid[:, :, 0].all(1).sum(), "of 96")
            continue
        for v in (0, 1):
            for i in range(96):
                rows.append(
                    {
                        "arm": arm,
                        "seen": bool(v),
                        "parent": i % 48 + 48,
                        "shared": i >= 48,
                        "eligible": valid[i, v, 0] and ok[i],
                        "win": pred[i, v, 0] == labels[i, 1 - v, 0]
                        and not tied[i, v, 0],
                        "changed": pred[i, v, 1] != clean[i, v, 1],
                        "tie": tied[i, v, 0],
                    }
                )
    return pd.DataFrame(rows)


def summarize(table):
    summary = []
    for (arm, seen), g in table.groupby(["arm", "seen"], sort=False):
        mask = g.eligible
        local = table[(table.arm == "zh") & (table.seen == seen)]
        if (
            not g[["parent", "shared", "eligible"]]
            .reset_index(drop=True)
            .equals(local[["parent", "shared", "eligible"]].reset_index(drop=True))
        ):
            raise ValueError("Unmatched cases")

        def paired(x):
            return x.to_numpy().reshape(2, 48).sum(axis=0)

        denom = DRAWS @ paired(mask)
        delta = DRAWS @ (paired(g.win & mask) - paired(local.win & local.eligible))
        lo, hi = np.quantile(delta[denom > 0] / denom[denom > 0], [0.025, 0.975])
        summary.append(
            {
                "arm": arm,
                "seen": seen,
                "n": len(g),
                "eligible": mask.sum(),
                "wins": (mask & g.win).sum(),
                "joint": (mask & g.win & ~g.changed).sum(),
                "all_wins": g.win.sum(),
                "ties": g.tie.sum(),
                "control_changes": g.changed.sum(),
                "delta_zh_low": lo,
                "delta_zh_high": hi,
            }
        )
    return pd.DataFrame(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    table = audit(args.run)
    result = summarize(table)
    print(result.round(3).to_string(index=False))
    args.out.mkdir(exist_ok=False, parents=True)
    table.to_csv(args.out / "cases.csv", index=False)
    result.to_csv(args.out / "summary.csv", index=False)
