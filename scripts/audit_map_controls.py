"""Reconstruct the Apertus shuffles and fixed-vector requests from the archived fits."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from audit_apertus_transfer import LANGS, desired, digest, read, recount


def permutation(seed):
    rng = np.random.default_rng(seed)
    while True:
        matches = rng.permutation(96)
        if all(i != j for i, j in enumerate(matches)):
            break
    flips = rng.permutation(96) % 2
    return [
        2 * n + int(bit != b)
        for n, b in zip(matches, flips, strict=True)
        for bit in (0, 1)
    ]


def audit(age):
    base = Path(f"runs/transfer-{age}")
    root = Path(f"runs/apertus-controls-{age}-v1")
    status = json.loads((root / "status.json").read_text())
    manifest = json.loads((root / "manifest.json").read_text())
    if (
        not status["complete"]
        or digest(manifest) != status["manifest"]
        or manifest["age"] != age
    ):
        raise ValueError("Wrong provenance")
    saved = pd.read_csv(root / "counts.csv").set_index(["source", "target", "arm"])
    panels = json.loads((base / "panels.json").read_text())
    donors, coords = [
        torch.load(base / name, map_location="cpu", weights_only=True)
        for name in ("check-donors.pt", "coordinates.pt")
    ]
    valid = np.logical_and.reduce(
        [
            read(
                base / f"check-{s}-donors.parquet",
                panels[s]["check_donor"],
                s,
                "check",
                True,
            )
            for s in LANGS
        ]
    )
    paths = set()
    maximum = 0.0
    for src, tgt in (LANGS, LANGS[::-1]):
        records = panels[tgt]["check"]
        clean = read(base / f"check-{tgt}-local-clean.parquet", records, tgt, "check")
        fit = coords["map"]
        y = fit[tgt].double().numpy()
        fixed = (y[1::2] - y[::2]).mean(axis=0)
        for arm in ("mapped", "fixed", "shuffle-31", "shuffle-32", "shuffle-33"):
            path = root / f"{src}-{tgt}-{arm}.parquet"
            paths.add(path)
            edited = read(path, records, tgt, "check", additive=arm == "fixed")
            np.testing.assert_array_equal(edited["before"], clean["before"])
            if arm == "fixed":
                target = (
                    clean["before"] + np.array([1, -1])[None, :, None, None] * fixed
                )
            else:
                local = fit.copy()
                if arm != "mapped":
                    local[tgt] = fit[tgt][permutation(int(arm.split("-")[-1]))]
                target = desired(donors, local, src, tgt, "mapped")[
                    :, :, None, :
                ].repeat(4, 2)
            np.testing.assert_allclose(
                edited["requested"], target, rtol=3e-4, atol=1e-3
            )
            relative = np.linalg.norm(edited["after"] - target) / np.linalg.norm(
                target - edited["before"]
            )
            maximum = max(maximum, relative)
            if relative > 0.01:
                raise ValueError("Projection replay failed")
            row, mask, wins = recount(clean, edited, valid)
            if arm == "mapped":
                reference = edited["pred"][:, :, 0]
            other = (edited["pred"][:, :, 2:] == clean["pred"][:, :, 2:]).all(2)
            row["joint"] = (other & wins).sum()
            matches = reference == edited["pred"][:, :, 0]
            row["matches"] = matches.sum()
            row["eligible_matches"] = (matches & mask).sum()
            for field in (
                "wins",
                "eligible",
                "joint",
                "all_hits",
                "ties",
                "matches",
                "eligible_matches",
                "original_mover_stable",
                "physical_stable",
            ):
                if saved.loc[(src, tgt, arm), field] != row[field]:
                    raise ValueError(f"{path} incorrect {field}")
    if len(saved) != 10 or paths != set(root.glob("*.parquet")):
        raise ValueError("Unexpected files")
    print(age, "verified 10 control arms, maximum relative error", maximum)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("ages", type=int, nargs="+")
    for age in parser.parse_args().ages:
        audit(age)
