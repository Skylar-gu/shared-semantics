"""Paired effects of naming an object and reminding the model of the tracking rule."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def paired(g, seed=30):
    key = ["base_world_id", "other_visible", "visible"]
    data = g.pivot(index=key, columns=["named", "hint"], values="correct").sort_index()
    if data.shape != (192, 4) or data.isna().any().any():
        raise ValueError("Expected a complete 48-history factorial panel")
    # Both target visibility states must be correct for each fixed other flag.
    pairs = data.groupby(level=[0, 1]).all().astype(float)
    hist = pairs.groupby(level=0).mean()
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(hist), size=(5000, len(hist)))
    base = hist[False, False]

    def estimate(series):
        samples = series.to_numpy()[draws].mean(1)
        return {
            "difference": series.mean(),
            "ci95": np.quantile(samples, [0.025, 0.975]).tolist(),
        }

    result = {}
    for name, k in [
        ("named", (True, False)),
        ("hint", (False, True)),
        ("both", (True, True)),
    ]:
        outcome = estimate(hist[k] - base)
        for label, v in [("seen", True), ("unseen", False)]:
            responses = data.xs(v, level="visible")
            old, new = responses[False, False], responses[k]
            outcome[label] = {
                "repaired": int((~old & new).sum()),
                "regressed": int((old & ~new).sum()),
            }
        result[name] = outcome
    result["interaction"] = estimate(
        hist[True, True] - hist[False, True] - hist[True, False] + base
    )
    return result


def errors(g):
    # On a single move of the queried object, its seen gold is the physical destination.
    keys = ["base_world_id", "other_visible", "named", "hint"]
    seen = g[g.visible].set_index(keys)
    missed = g[~g.visible].set_index(keys)
    missed = missed.loc[seen.index]
    if not seen.index.is_unique or (seen.gold == missed.gold).any():
        raise ValueError("A visibility flip should change the target location")
    physical = missed.pred == seen.gold
    if not (missed.correct == (missed.pred == missed.gold)).all():
        raise ValueError("Incorrect scoring")
    return {
        "n": len(seen),
        "seen_correct": int(seen.correct.sum()),
        "unseen_correct": int(missed.correct.sum()),
        "unseen_destination": int(physical.sum()),
        "unseen_third_box": int((~physical & ~missed.correct).sum()),
    }


def interference(frame, seed=30):
    """Condition on missing the target and toggle only the other observation."""
    data = frame[~frame.named & ~frame.hint & ~frame.visible]
    key = ["base_world_id", "language", "event_index"]
    paired = data.pivot(index=key, columns="other_visible", values="correct")
    if len(paired) != 288 or paired.isna().any().any():
        raise ValueError("Incomplete interference controls")
    if (data.groupby(key).gold.nunique() != 1).any():
        raise ValueError("Other visibility changed target gold")
    a, b = paired[False], paired[True]
    gap = (a.astype(float) - b.astype(float)).groupby(level=0).mean()
    draws = np.random.default_rng(seed).integers(len(gap), size=(5000, len(gap)))
    return {
        "worlds": len(gap),
        "pairs": len(paired),
        "difference": gap.mean(),
        "ci95": np.quantile(gap.to_numpy()[draws].mean(1), [0.025, 0.975]).tolist(),
        "right_to_wrong": int((a & ~b).sum()),
        "wrong_to_right": int((~a & b).sum()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    frame = pd.DataFrame(
        [
            r
            for f in (args.run / "shards").glob("*.json")
            for r in json.loads(f.read_text())
        ]
    )
    if not frame.render_id.is_unique or len(frame) != 4608:
        raise ValueError("Incomplete run")
    results = {
        f"{lang}_{t}": {
            **paired(g),
            "errors": {
                "all": errors(g),
                "original": errors(g[~g.named & ~g.hint]),
                "other_seen": errors(g[g.other_visible & ~g.named & ~g.hint]),
                "other_unseen": errors(g[~g.other_visible & ~g.named & ~g.hint]),
            },
        }
        for (lang, t), g in frame.groupby(["language", "event_index"])
    }
    results["interference"] = interference(frame)
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
