"""Read paired development predictions. All comparisons are within language."""

import argparse
import json
from pathlib import Path

from shared_computation.binding import leakage
from shared_computation.selectivity_report import (
    Bootstrap,
    controls,
    correct,
    hit,
    stable,
    targets,
)


def read(folder, name):
    rows = [
        row
        for file in sorted(folder.glob(name + "_[0-9]*.json"))
        for row in json.loads(file.read_text())
    ]
    data = {(r["world_id"], r["visible"], r["query"]): r for r in rows}
    if not rows or len(data) != len(rows):
        raise ValueError(f"Empty or duplicate predictions for {folder}/{name}")
    return data


def summarize(root, lang, condition, arms):
    folder = root / lang / condition
    worlds = json.loads((root / lang / (condition + "_worlds.json")).read_text())
    ids = {w["world_id"] for w in worlds}
    is_binding = condition.startswith("event")
    queries = (
        ["observer", "unrelated"]
        if is_binding
        else ["observer", "unrelated", "mover", "physical"]
    )
    expected = {(w, v, q) for w in ids for v in (False, True) for q in queries}
    indexed = {arm: read(folder, arm) for arm in arms}
    first = indexed["trained"]
    partner = {w: first[w, False, "observer"]["donor"] for w in ids}
    for arm, table in indexed.items():
        if set(table) != expected:
            raise ValueError(f"Incomplete {arm}")
        for (w, v, q), r in table.items():
            ref = first[w, v, q]
            d = partner[w]
            if any(
                r[k] != ref[k]
                for k in ["gold", "clean", "cf_gold", "donor", "render_id", "donor_ok"]
            ):
                raise ValueError("Unmatched intervention")
            if d == w or partner[d] != w or r["donor"] != d or r["language"] != lang:
                raise ValueError("Unmatched donor")
            if r["cf_gold"] != table[w, not v, q]["gold"] or (q == "observer") != (
                r["gold"] != r["cf_gold"]
            ):
                raise ValueError("Bad oracle")
            if r["donor_ok"] != all(
                correct(table[d, x, "observer"]) for x in (True, False)
            ):
                raise ValueError("Eligibility mismatch")
    estimate = Bootstrap(partner, 5000, 30).estimate
    target = [r for r in first.values() if r["query"] == "observer"]
    cleanpairs = sum(
        all(correct(first[w, v, "observer"]) for v in (True, False)) for w in ids
    )
    summary = {
        "worlds": len(ids),
        "clean_pairs": cleanpairs,
        "clean_correct": sum(map(correct, target)),
        "conditions": {},
    }
    for name, table in indexed.items():
        rows = list(table.values())
        arm = {
            "target": targets(rows, estimate, hit),
            "controls": {},
            "donor_copies": sum(
                r["donor_copy"] for r in rows if r["query"] == "observer"
            ),
        }
        for q in queries[1:]:
            group = [r for r in rows if r["query"] == q]
            both = [
                r
                for r in group
                if correct(r) and correct(table[r["world_id"], not r["visible"], q])
            ]
            arm["controls"][q] = {
                **controls(group, estimate),
                "both_correct_preserved": estimate(both, stable),
                "natural_flip_matches": sum(
                    not stable(r)
                    and r["pred"] == table[r["world_id"], not r["visible"], q]["clean"]
                    for r in group
                ),
            }
        if is_binding:
            arm["leakage"] = leakage(rows, worlds)
            for label, opposite in [("opposite", True), ("matching", False)]:
                subset = [
                    table[w["world_id"], w["base_visible"] == opposite, "observer"]
                    for w in worlds
                ]
                arm[label] = targets(subset, estimate, hit)
        summary["conditions"][name] = arm
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "condition", choices=["eval", "paraphrase", "event1", "event2"], nargs="+"
    )
    args = parser.parse_args()
    result = {}
    for name in args.condition:
        arms = ["trained", "full", "random"]
        if name == "eval":
            arms += ["reverse", "mean"]
        result[name] = {
            lang: summarize(args.root, lang, name, arms) for lang in ["en", "fr", "zh"]
        }
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
