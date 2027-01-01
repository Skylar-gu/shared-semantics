"""Pair translation checks that reverse only the visibility clause."""

import argparse
from pathlib import Path

import pandas as pd

from experiments.africomet_audit import parts


def pair_scores(table):
    full = table.loc[table.part == "full"]
    rows = []
    for (lang, world, query), group in full.groupby(["lang", "world", "query"]):
        if len(group) != 2 or set(group.visible) != {False, True}:
            raise ValueError("Missing or repeated source condition")
        missed, seen = (r for r in group.sort_values("visible").itertuples())
        if missed.wrong != seen.mt or seen.wrong != missed.mt:
            raise ValueError("Unpaired reversals")
        for field in ("src", "mt"):
            a, b = parts(getattr(missed, field)), parts(getattr(seen, field))
            if {k for k in a if a[k] != b[k]} != {"cue"}:
                raise ValueError("Contrast is not isolated to visibility")
        if group[["score", "foil"]].isna().any().any():
            raise ValueError("Missing scores")
        a, b = missed.score - missed.foil, seen.score - seen.foil
        classification = {
            (True, True): "both faithful",
            (True, False): "always missed",
            (False, True): "always seen",
            (False, False): "both reversed",
        }
        rows.append(
            {
                "lang": lang,
                "world": world,
                "query": query,
                "missed_id": missed.id,
                "seen_id": seen.id,
                "missed_margin": a,
                "seen_margin": b,
                "result": "tie" if a == 0 or b == 0 else classification[a > 0, b > 0],
            }
        )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("scores", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    pairs = pair_scores(pd.read_csv(args.scores))
    print(pd.crosstab(pairs.lang, pairs.result).to_string())
    pairs.to_csv(args.out, index=False, mode="x")
