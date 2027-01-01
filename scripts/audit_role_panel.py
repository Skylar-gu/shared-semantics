"""Recompute both-correct pairs directly from two-witness token scores."""

import argparse
from pathlib import Path

import pandas as pd


def audit(folder):
    raw = pd.read_parquet(folder / "raw.parquet")
    summary = pd.read_csv(folder / "qualification.csv")
    if len(raw) != 13824 or len(summary) != 12 or raw.render_id.duplicated().any():
        raise ValueError("Incomplete panel")
    obs = {}
    for r in raw.itertuples():
        i = {"A": 0, "B": 1}.get(r.query)
        seen = i is None or r.access[i] == "1"
        gold = r.destination if seen else 1 - r.destination
        margin = r.logits[gold] - r.logits[1 - gold]
        if r.codes[gold] != r.gold or margin != r.margin:
            raise ValueError("Label mismatch")
        key = (r.language, r.wording, r.query, r.world_id, r.order, r.access)
        if key in obs:
            raise ValueError("Repeated cell")
        obs[key] = margin > 0
    for row in summary.itertuples():
        success = True
        for role in ["A", "B", "physical"]:
            idx = {"A": 0, "B": 1}.get(role)
            answers = []
            both = []
            stem = row.language, "control" if idx is None else row.wording, role
            for key, ok in obs.items():
                if key[:3] != stem:
                    continue
                *_, order, access = key
                if row.task == "swap" and access[0] == access[1]:
                    continue
                answers.append(ok)
                if idx is None or access[idx] == "1":
                    continue
                if row.task == "swap":
                    alt = order[::-1], access[::-1]
                else:
                    alt = order, access[:idx] + "1" + access[idx + 1 :]
                both.append(ok and obs[(*key[:4], *alt)])
            if sum(answers) != getattr(row, role + "_strict") or len(
                answers
            ) != getattr(row, role + "_n"):
                raise ValueError("Accuracy mismatch")
            success &= sum(answers) >= 0.8 * len(answers)
            if idx is not None:
                if sum(both) != getattr(row, role + "_both") or len(both) != getattr(
                    row, role + "_pairs"
                ):
                    raise ValueError("Pair count mismatch")
                success &= sum(both) >= 0.75 * len(both)
        if bool(success) != row.point_pass:
            raise ValueError("Gate mismatch")
    print("Verified", len(obs), "prompts and", len(summary), "screens")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    audit(parser.parse_args().folder)
