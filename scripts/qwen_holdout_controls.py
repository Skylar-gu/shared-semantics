"""Descriptive control breakdown on the 48 validation pairs per language."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def destination_shared(world):
    (event,) = world["variants"]["0"]["events"]
    (seen,) = world["variants"]["1"]["events"]
    initial = world["initial"]
    item = event["object"]
    if (
        item not in (0, 1)
        or event["visible"]
        or not seen["visible"]
        or seen != {**event, "visible": True}
        or len(initial) != 2
        or len(set(initial)) != 2
        or event["destination"] == initial[item]
        or {*initial, event["destination"]} - {0, 1, 2}
    ):
        raise ValueError("Invalid move or mismatched visibility pair")
    return event["destination"] == initial[1 - item]


def strict(rows, field):
    return np.array(
        [
            scores[list(codes).index(gold)]
            > max(s for c, s in zip(codes, scores, strict=True) if c != gold)
            for scores, codes, gold in zip(
                rows[field], rows.codes, rows.gold, strict=True
            )
        ]
    )


def breakdown(table, run, summaries):
    results = []
    for target in ("en", "fr", "zh"):
        worlds, _, _ = json.loads((run / f"recipient-{target}-panel.json").read_text())
        labels = {w["world_id"]: destination_shared(w) for w in worlds}
        valid = {f"pictured-dev-93-recipient-{i:03d}" for i in range(48, 96)}
        for source in ("en", "fr", "zh"):
            rows = table.loc[
                table.world_id.isin(valid)
                & (table["query"] == "unrelated")
                & (table.arm == "opposite")
                & (table.source == source)
                & (table.target == target)
            ].copy()
            if (
                set(zip(rows.world_id, rows.visible, strict=True))
                != {(w, v) for w in valid for v in (False, True)}
                or len(rows) != 96
                or not rows.gold.eq(rows.cf_gold).all()
            ):
                raise ValueError("Missing or repeated control, or gold change")
            rows["shared"] = rows.world_id.map(labels)
            rows["changed"] = rows.clean != rows.pred
            clean, after = strict(rows, "clean_logits"), strict(rows, "logits")
            rows["lost"] = clean & ~after
            rows["repaired"] = ~clean & after
            ref = summaries.loc[(source, target)]
            if (
                (96 - rows.changed.sum(), rows.lost.sum(), rows.repaired.sum())
                != (ref.unrelated_stable, ref.unrelated_lost, ref.unrelated_repaired)
                or rows.shared.isna().any()
                or rows.shared.sum() != 48
            ):
                raise ValueError("Split recount mismatch")
            for shared, group in rows.groupby("shared"):
                results.append(
                    {
                        "source": source,
                        "target": target,
                        "shared_box": shared,
                        "changed_observer_pairs": group.world_id.nunique(),
                        "attempts": len(group),
                        **{k: group[k].sum() for k in ("changed", "lost", "repaired")},
                    }
                )
    return pd.DataFrame(results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("split", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    arms = pd.read_csv(args.split / "arms.csv")
    ref = arms.loc[(arms.split == "validation") & (arms.arm == "opposite")].set_index(
        ["source", "target"]
    )
    breakdown(
        pd.read_parquet(args.run / "interventions.parquet"), args.run, ref
    ).to_csv(args.out, index=False, mode="x")
