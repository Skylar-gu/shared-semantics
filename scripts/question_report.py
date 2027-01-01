"""Audit the placement replay, then score the paired question-position experiment."""

import argparse
import hashlib
import json
from itertools import permutations
from pathlib import Path

import numpy as np
import pandas as pd
from order_report import contrast, metrics, panel


def hash_json(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def validate(run, main):
    def load(f):
        return json.loads((run / f"{f}.json").read_text())

    manifest, status = load("manifest"), load("status")
    if not status["complete"] or status["manifest"] != hash_json(manifest):
        raise ValueError("Incomplete manifest")
    for f, h in status["hashes"].items():
        if hashlib.sha256((run / f).read_bytes()).hexdigest() != h:
            raise ValueError(f"Data mismatch {f}")
    baseline = json.loads((main / "manifest.json").read_text())
    for k in ("orders", "seed", "layer", "config", "lang", "batch"):
        assert manifest[k] == baseline[k]
    assert manifest["basis"] == baseline["hashes"][-1]
    ref = panel(main)
    rows = [
        r
        for i, r in enumerate(
            json.loads((main / "panels.json").read_text())["recipient"][2]
        )
        if i % 4 < 2
    ]
    dx = json.loads((main / "edits.json").read_text())["shifts"]
    variants = load("variants")
    assert hash_json(variants) == manifest["panel"]
    assert len(variants) == 12 and len(status["hashes"]) == 25
    arms = ("clean", "common")
    results = {}
    for placement in ("before", "after"):
        arrays = {arm: [] for arm in arms}
        for j, perm in enumerate(permutations(range(3))):
            key = f"{j}-{placement}"
            group = variants[key]
            for a, b in zip(rows, group, strict=True):
                stem, q, options = a["text"].rsplit("\n", 2)
                choices = "   ".join(options.split("   ")[i] for i in perm)
                lines = (
                    [stem, q, choices] if placement == "before" else [stem, choices, q]
                )
                assert b["text"] == "\n".join(lines)
                assert (
                    hashlib.sha256(b["text"].encode()).hexdigest()
                    == b["prompt_checksum"]
                )
                for k in (
                    "render_id",
                    "gold",
                    "codes",
                    "visible",
                    "query",
                    "code_ids",
                    "code_to_index",
                ):
                    assert a[k] == b[k]
                end = a["positions"]["event_end"] + 1
                assert a["ids"][:end] == b["ids"][:end]
                for k, (s, e) in a["spans"].items():
                    lo, hi = b["spans"][k]
                    assert a["text"][s:e] == b["text"][lo:hi]
            for arm in arms:
                predictions = load(key + "-" + arm)
                np.testing.assert_allclose(
                    [r["shift"] for r in predictions],
                    np.repeat(dx[arm], 2, axis=0),
                    atol=0.0005,
                    rtol=0.0001,
                )
                for r, b in zip(predictions, group, strict=True):
                    assert (
                        r["id"] == b["render_id"] and r["hash"] == b["prompt_checksum"]
                    )
                    assert b["codes"][np.argmax(r["logits"])] == r["pred"]
                logits = np.array([r["logits"] for r in predictions])
                assert logits.shape == (384, 3) and np.isfinite(logits).all()
                arrays[arm].append(logits.reshape(96, 2, 2, 3))
        p = {"gold": ref["gold"][:, :, :, :2], "mapping": ref["mapping"][:, :, :, :2]}
        p.update({a: np.stack(arrays[a], axis=1) for a in arms})
        results[placement] = p
    return results, ref


def summarize(run, main):
    panels, ref = validate(run, main)
    draws = np.random.default_rng(147).multinomial(96, [1 / 96] * 96, 5000)
    position = (
        ref["orders"][None, :, None, :] == ref["gold"][:, :, :, 1, None]
    ).argmax(-1)
    replay = {}
    for a in ("clean", "common"):
        original = ref[a][:, :, :, :2]
        new = panels["before"][a]
        replay[a + "_agreed"] = (original.argmax(-1) == new.argmax(-1)).sum()
        replay[a + "_n"] = new[..., 0].size
        replay[a + "_mean_abs_delta"] = np.abs(original - new).mean()
    pairs = {}
    for name, p in panels.items():
        scores = metrics(p, "common")
        values = {
            k: scores[k]
            for k in (
                "observer",
                "correct",
                "edited_correct",
                "counter",
                "joint",
                "changed",
            )
        }
        values["both_strict"] = (
            scores["joint"] & scores["correct"] & scores["edited_correct"]
        )
        for k in ("correct", "edited_correct", "changed"):
            x = values[k]
            first, last = (x[position == pos].reshape(96, -1) for pos in (0, 2))
            values[k + "_first"] = first
            values[k + "_last"] = last
            values[k + "_gap"] = first.astype(float) - last
        pairs[name] = values
    differences = []
    for k, after in pairs["after"].items():
        before = pairs["before"][k]
        differences.append(
            {
                "language": run.name,
                "metric": k,
                "n": after.size,
                **contrast(after, before, draws),
            }
        )
    return {"language": run.name, **replay}, differences


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--main", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    checks, rows = [], []
    for run in args.runs:
        check, table = summarize(run, args.main / run.name)
        checks.append(check)
        rows.extend(table)
    pd.DataFrame(checks).to_csv(args.out / "replay.csv", index=False)
    pd.DataFrame(rows).rename(columns={"a": "after", "b": "before"}).to_csv(
        args.out / "placement.csv", index=False
    )
