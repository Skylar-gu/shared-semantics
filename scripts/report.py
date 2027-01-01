"""Aggregate completed pilot outputs, preserving within-world dependence."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def summarize(path, lang):
    base = path / lang / "contrasts"
    entries = {}
    for arm in ["clause", "clause_random", "reverse", "identity"]:
        records = [
            row
            for file in sorted(base.glob(arm + "_[0-9]*.json"))
            for row in json.loads(file.read_text())
        ]
        frame = pd.DataFrame(records).set_index("render_id").sort_index()
        if not frame.index.is_unique:
            raise ValueError("Duplicate intervention IDs")
        if arm != "clause" and not frame.index.equals(entries["clause"].index):
            raise ValueError("Unmatched intervention IDs")
        entries[arm] = frame
    x = entries["clause"]
    prompts = {
        (r["world_id"], r["visible"]): r
        for r in json.loads((path / "dev_prompts.json").read_text())
        if r["language"] == lang and r["query"] == "observer"
    }
    target = x[x["query"] == "observer"]
    copies = 0
    for row in target.itertuples():
        donor = prompts[row.donor, not row.visible]
        copies += int(row.top == donor["code_ids"][donor["codes"].index(donor["gold"])])
    eligible = (x["query"] == "observer") & x.donor_ok & (x.clean == x.gold)
    control = x["query"] != "observer"
    # Each world also serves as its partner's donor. Use the unordered pair
    # as a bootstrap block so both directions stay in every resample.
    cluster = x.apply(lambda r: min(r.world_id, r.donor), axis=1)
    counts = (
        pd.DataFrame(
            {
                "n": eligible,
                "hits": eligible & (x.pred == x.cf_gold),
                "sham": eligible & (entries["clause_random"].pred == x.cf_gold),
                "preserved": control & (x.pred == x.clean),
                "controls": control,
            }
        )
        .groupby(cluster)
        .sum()
    )
    rng = np.random.default_rng(30)
    draws = counts.to_numpy()[rng.integers(len(counts), size=(5000, len(counts)))].sum(
        1
    )
    n, hits, sham, preserved, total = draws[draws[:, 0] > 0].T

    def ci(a):
        return np.quantile(a, [0.025, 0.975]).tolist() if len(a) else None

    return {
        "language": lang,
        "clusters": len(counts),
        "donor_top_matches": copies,
        "changed": len(target),
        "unconditional_success": int((target.pred == target.cf_gold).sum()),
        "specificity_by_query": {
            q: int((r.pred == r.clean).sum()) for q, r in x[control].groupby("query")
        },
        "eligible": int(eligible.sum()),
        "success": int((eligible & (x.pred == x.cf_gold)).sum()),
        "iia_ci": ci(hits / n),
        "lift_vs_noise_ci": ci((hits - sham) / n),
        "specificity_ci": ci(preserved / total),
        "preserved": int((control & (x.pred == x.clean)).sum()),
        "controls": int(control.sum()),
        "sham_hits": {
            key: int((eligible & (arm.pred == x.cf_gold)).sum())
            for key, arm in entries.items()
            if key != "clause"
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("--pilot", default="pilot")
    parser.add_argument("--within", default="within")
    args = parser.parse_args()
    root = args.root
    f = pd.read_csv(root / args.pilot / "behavior.csv")
    if len(f) != 9216 or not f.render_id.is_unique:
        raise ValueError("Expected 9216 distinct prompts")
    if not (root / args.within / "within.json").exists():
        raise ValueError("Within-language evaluation not complete")
    profile = [
        json.loads(p.read_text())["profile"]
        for p in (root / args.pilot / "scores").glob("*.json")
    ]
    result = {
        "tokens": int(f.tokens.sum()),
        "seconds": sum(x["seconds"] for x in profile),
        "allocated": max(x["allocated"] for x in profile),
        "reserved": max(x["reserved"] for x in profile),
        "within": [summarize(root / args.within, l) for l in ["en", "fr", "zh"]],
    }
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
