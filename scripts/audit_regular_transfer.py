"""Audit supplemental translated-donor files against the frozen parent run."""

import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from audit_apertus_transfer import ARMS, KEY, LANGS, desired, digest, read, recount


def audit(age):
    base = Path(f"runs/transfer-{age}")
    root = Path(f"runs/regular-transfer-{age}")
    parent = json.loads((base / "status.json").read_text())
    manifest = json.loads((root / "provenance/manifest.json").read_text())
    status = json.loads((root / "status.json").read_text())
    if not (
        status["complete"]
        and status["manifest"] == digest(manifest)
        and status["parent"] == manifest["parent"] == parent["manifest"]
        and status["modes"] == manifest["modes"]
        and age == manifest["age"]
    ):
        raise ValueError("Mismatched supplement")
    for name in ("coordinates.pt", "select-donors.pt", "check-donors.pt"):
        if (
            hashlib.sha256((base / name).read_bytes()).hexdigest()
            != manifest["records"][name]
        ):
            raise ValueError("Changed fit or donors")
    pre = pd.read_csv(root / "before/regular-qualification.csv")
    cross = pre[pre.source != pre.target]
    for mode in ("native", "mapped"):
        rows = cross[cross.basis == mode]
        if len(rows) != 4 or (
            (mode in status["modes"])
            != (rows.required_locals.all() and not rows.measured.any())
        ):
            raise ValueError("Incorrect supplement coverage")
    paths = set()
    panels = json.loads((base / "panels.json").read_text())
    table = pd.read_csv(root / "after/regular-arms.csv").set_index(KEY)
    fitting = torch.load(
        base / "coordinates.pt", weights_only=True, map_location="cpu"
    )["map"]
    for split in ("select", "check"):
        donors = torch.load(
            base / f"{split}-donors.pt", weights_only=True, map_location="cpu"
        )
        valid = np.logical_and.reduce(
            [
                read(
                    base / f"{split}-{lang}-donors.parquet",
                    panels[lang][split + "_donor"],
                    lang,
                    split,
                    True,
                )
                for lang in LANGS
            ]
        )
        for src, mode in product(LANGS, status["modes"]):
            tgt = next(l for l in LANGS if l != src)
            panel = panels[tgt][split]
            clean = read(base / f"{split}-{tgt}-local-clean.parquet", panel, tgt, split)
            expected = desired(donors, fitting, src, tgt, mode)
            for arm in ARMS:
                key = (split, src, tgt, mode, arm)
                path = root / ("-".join(key) + ".parquet")
                paths.add(path)
                edited = read(path, panel, tgt, split)
                np.testing.assert_allclose(
                    edited["requested"][:, :, 0],
                    expected[:, ::-1] if arm == "same" else expected,
                    rtol=3e-4 if mode == "mapped" else 0,
                    atol=1e-3 if mode == "mapped" else 0,
                )
                counts, _, hits = recount(clean, edited, valid)
                stable = (clean["pred"][:, :, 2:] == edited["pred"][:, :, 2:]).all(2)
                counts["joint"] = (hits & stable).sum()
                row = table.loc[key]
                for field in (
                    "eligible",
                    "wins",
                    "ties",
                    "joint",
                    "add",
                    "remove",
                    "observer_stable",
                    "physical_stable",
                    "original_mover_stable",
                    "switches",
                    "all_hits",
                ):
                    if counts[field] != row[field]:
                        raise ValueError(f"{path} {field}")
    if paths != set(root.glob("*.parquet")):
        raise ValueError("Unexpected supplemental files")
    print(f"{root} verified {len(paths)} supplemental files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ages", type=int, nargs="+")
    for age in parser.parse_args().ages:
        audit(age)
