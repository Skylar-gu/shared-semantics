"""Generate a blind French packet from deterministic development renderers.

Run with PYTHONPATH=src:experiments uv run --frozen python -m experiments.french_review --out runs/fr-review
"""

import argparse
import csv
import hashlib
import random
from itertools import product
from pathlib import Path

from polarity import panel

from experiments import apertus_transfer, calibration, qwen_ablation, role_panel
from shared_computation import holdout

COLUMNS = (
    "id",
    "story_and_question",
    "answer",
    "moves_and_witnesses",
    "ambiguity",
    "suggested_revision",
)
KEY = ("id", "language", "panel", "world_id", "render_id", "query", "access", "gold")


def sample():
    worlds, _, regular = calibration.challenge(version=2)
    selected = {w["world_id"] for w in worlds[:2]}
    for r in regular:
        if (
            r["language"] == "fr"
            and r["world_id"] in selected
            and r["query"] == "observer"
        ):
            yield "calibration-v2", r
    for r in panel(version=2):
        if (
            r["language"] == "fr"
            and r["world_id"] in selected
            and r["form"] == "reversed"
        ):
            yield "polarity-v2", {**r, "query": "observer"}
    for r in qwen_ablation.dev_rows()["fr"]:
        if r["world_id"] in selected and r["query"] in ("visibility", "preference"):
            yield "ablation-v2", r

    pools, _ = holdout.panel(93)
    for side, i, q in (
        ("recipient", 0, "observer"),
        ("recipient", 24, "observer"),
        ("recipient", 48, "unrelated"),
        ("recipient", 72, "physical"),
        ("donor", 0, "observer"),
        ("donor", 24, "observer"),
    ):
        for seen in [False, True]:
            yield "pictured-" + side, holdout.render(pools[side][i], "fr", q, seen)

    for split in ("select", "check"):
        for r in apertus_transfer.panel("fr", split):
            if r["world_id"].endswith("-000") and (
                r["query"] == "observer" or split == "check"
            ):
                yield "apertus-" + split, r

    world = next(role_panel.worlds("dev"))
    for order, access in product(("AB", "BA"), ("00", "01", "10", "11")):
        for r in role_panel.render(world, "fr", order, access):
            if r["wording"] == "viewpoint" and (
                order == "AB" or access in ("01", "10")
            ):
                yield "two-viewpoint", r
            elif r["wording"] == "belief" and order == "AB" and access in ("01", "10"):
                yield "two-belief", r


def supplemental():
    """Both witness assignments at fixed predicate order on one matched history."""
    from experiments import role_viewpoint

    for literal in (False, True):
        for r in role_viewpoint.prompts("dev", literal):
            if (
                r["world_id"] == "role-panel-dev-000"
                and r["language"] == "fr"
                and r["access"] in ("01", "10")
                and r["query"] in ("A", "B")
            ):
                yield "two-" + r["wording"], r


def packet(viewpoints=False):
    forms = []
    keys = []
    ids = set()
    for source, r in supplemental() if viewpoints else sample():
        text = r["text"]
        digest = hashlib.sha256(text.encode()).hexdigest()
        idx = digest[:12]
        if (
            r["language"] != "fr"
            or idx in ids
            or r.get("prompt_checksum", digest) != digest
            or r["gold"] not in r["codes"]
            or not r["world_id"].startswith(
                (
                    "dev-31-1-",
                    "pictured-dev-93-",
                    "simple-select-",
                    "simple-check-",
                    "role-panel-dev-",
                )
            )
        ):
            raise ValueError("Invalid French review item")
        ids.add(idx)
        forms.append([idx, text, "", "", "", ""])
        access = r["access"] if "access" in r else str(int(r["visible"]))
        if r["query"] == "preference":
            access = ""  # The sentence describes taste, without implying an observer.
        keys.append(
            [
                idx,
                "fr",
                source,
                r["world_id"],
                r["render_id"],
                r["query"],
                access,
                r["gold"].strip(),
            ]
        )
    random.Random(31).shuffle(forms)
    return forms, keys


def write(out, viewpoints=False):
    forms, keys = packet(viewpoints)
    tag = "fr-viewpoints" if viewpoints else "fr"
    paths = [out / f"{tag}.csv", out / f"{tag}-key.csv"]
    if any(p.exists() for p in paths):
        raise FileExistsError("Use a fresh review destination")
    out.mkdir(parents=True, exist_ok=True)
    for path, fields, rows in zip(paths, [COLUMNS, KEY], [forms, keys], strict=True):
        with path.open("x", encoding="utf-8", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(fields)
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--viewpoints", action="store_true")
    args = parser.parse_args()
    write(args.out, args.viewpoints)
