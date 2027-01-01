"""Descriptive bounds for the one-witness qualification series."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

DRAWS = np.random.default_rng(31).multinomial(96, np.full(96, 1 / 96), size=5000)
LANGS = ["en", "fr"]
THRESHOLDS = {
    "observer": 0.8,
    "physical": 0.8,
    "paired": 0.75,
    "iia": 0.7,
    "mover": 0.9,
    "physical_stability": 0.9,
    "same": 0.9,
}


def limits(values, mask=None):
    if mask is None:
        mask = np.ones_like(values, dtype=bool)
    if values.shape != mask.shape or not len(values) == 96:
        raise ValueError("Malformed clusters")
    numer = DRAWS @ np.logical_and(values, mask).reshape(96, -1).sum(1)
    denom = DRAWS @ mask.reshape(96, -1).sum(1)
    if not (denom > 0).all():
        return np.nan, np.nan
    return np.quantile(numer / denom, [0.025, 0.975])


def read(path, key):
    frame = pd.read_parquet(path)
    return frame.pivot(
        index=["world_id", "visible"], columns="query", values=key
    ).sort_index()


def assess(path, table, split, target):
    valid = np.ones(96, dtype=bool)
    for lang in LANGS:
        donor = pd.read_parquet(path / f"{split}-{lang}-donors.parquet")
        valid &= donor.margin.gt(0).groupby(donor.world_id).all().to_numpy()
    base = path / f"{split}-{target}-local-clean.parquet"
    pred = read(base, "pred")
    clean = read(base, "margin") > 0
    eligible = clean.observer.to_numpy() & valid[read(base, "idx").observer.to_numpy()]
    reference = table[(table.split == split) & (table.target == target)]
    behavior = reference[reference.arm == "clean"].iloc[0]
    if eligible.sum() != behavior.eligible:
        raise ValueError("Wrong denominator")
    data = {
        "observer": clean.observer.to_numpy().reshape(-1, 2),
        "physical": clean.physical.to_numpy().reshape(-1, 2),
        "paired": clean.observer.to_numpy().reshape(-1, 2).all(1),
    }
    info = {
        "split": split,
        "target": target,
        "age": int(behavior.age),
        "observer": int(behavior.observer),
        "physical": int(behavior.physical_correct),
        "paired": int(behavior.paired),
        "donors": int(valid.sum()),
        "eligible": int(eligible.sum()),
        "competent": bool(behavior.competent),
    }
    for name, value in data.items():
        info[name + "_lo"], info[name + "_hi"] = limits(value)
    rows = []
    for arm in reference[reference.arm == "swap"].itertuples():
        tag = target if arm.source == target else arm.source + "-" + target
        prefix = path / f"{split}-{tag}-{arm.basis}"
        changed = read(str(prefix) + "-swap.parquet", "pred")
        same = read(str(prefix) + "-same.parquet", "pred")
        after = read(str(prefix) + "-swap.parquet", "margin")
        win = after.observer.lt(0).to_numpy()
        if (eligible & win).sum() != arm.wins:
            raise ValueError("Different strict wins")
        row = {
            **info,
            "source": arm.source,
            "basis": arm.basis,
            "wins": arm.wins,
            "joint": arm.joint,
            "ties": arm.ties,
            "screen": bool(arm.pass_screen),
            "gap": getattr(arm, "gap", None),
            "gap_upper": getattr(arm, "gap_upper", None),
            "sham_lower": arm.sham_lower,
            "iia_lo": arm.iia_low,
            "iia_hi": arm.iia_high,
        }
        for name, value in {
            "mover": changed.mover == pred.mover,
            "original_mover": changed.original_mover == pred.original_mover,
            "physical_stability": changed.physical == pred.physical,
            "same": same.observer == pred.observer,
        }.items():
            row[name] = int(value.sum())
            row[name + "_lo"], row[name + "_hi"] = limits(
                value.to_numpy().reshape(-1, 2)
            )
        row["component_bounds"] = row["screen"] and all(
            row[k + "_lo"] >= v for k, v in THRESHOLDS.items()
        )
        rows.append(row)
    return info, rows, eligible


def directions(ages, summary, probes):
    for age in ages:
        for split in ["select", "check"]:
            for src, tgt in [LANGS, LANGS[::-1]]:
                probe = probes[
                    (probes.age == age)
                    & (probes.split == split)
                    & (probes.source == src)
                    & (probes.target == tgt)
                ].iloc[0]
                z = (
                    summary[(summary.age == age) & (summary.split == split)]
                    if len(summary)
                    else summary
                )
                for mode in ("native", "mapped"):
                    row = {
                        "age": age,
                        "split": split,
                        "source": src,
                        "target": tgt,
                        "mode": mode,
                        "readout_both": probe.both,
                        "readout_pairs": probe.pairs,
                    }
                    row["state"] = "unqualified local controls"
                    if len(z):
                        local = z[
                            (z.source == z.target)
                            & (
                                (z.basis == "local")
                                if mode == "mapped"
                                else (
                                    ((z.target == "en") & (z.basis == "local"))
                                    | ((z.target == "fr") & (z.basis == "native"))
                                )
                            )
                        ]
                        if len(local) == 2 and local.screen.all():
                            cross = z[
                                (z.source == src)
                                & (z.target == tgt)
                                & (z.basis == mode)
                            ]
                            row["state"] = "selection gate closed"
                            if len(cross):
                                r = cross.iloc[0]
                                row.update(
                                    {
                                        "wins": r.wins,
                                        "eligible": r.eligible,
                                        "gap": r.gap,
                                        "gap_upper": r.gap_upper,
                                        "local_bounds": local.component_bounds.all(),
                                        "cross_bounds": r.component_bounds,
                                        "state": "screen passed"
                                        if r.screen
                                        else "screen missed",
                                    }
                                )
                    yield row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ages", type=int, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    frames, probes, behavior, rows, hashes = [], [], [], [], set()
    masks = {}
    for age in sorted(set(args.ages)):
        path = Path(f"runs/transfer-{age}")
        if not json.loads((path / "status.json").read_text())["complete"]:
            raise ValueError("Incomplete run")
        hashes.add(json.loads((path / "manifest.json").read_text())["panel_hash"])
        frames.append(pd.read_csv(path / "qualification.csv"))
        probes.append(pd.read_csv(path / "readouts.csv"))
        for split in ["select", "check"]:
            for lang in LANGS:
                info, edits, mask = assess(path, frames[-1], split, lang)
                behavior.append(info)
                rows.extend(edits)
                masks.setdefault((split, lang), []).append(mask)
    if len(hashes) != 1:
        raise ValueError("Changed prompts")
    clean = pd.DataFrame(behavior)
    clean["common_eligible"] = [
        np.logical_and.reduce(masks[r.split, r.target]).sum()
        for r in clean.itertuples()
    ]
    clean.to_csv(args.out / "simple-behavior.csv", index=False)
    all_probes = pd.concat(probes)
    all_probes.to_csv(args.out / "simple-readouts.csv", index=False)
    edit = pd.DataFrame(rows)
    edit.to_csv(args.out / "simple-intervals.csv", index=False)
    pd.concat(frames).to_csv(args.out / "simple-arms.csv", index=False)
    pd.DataFrame(directions(sorted(set(args.ages)), edit, all_probes)).to_csv(
        args.out / "simple-transport.csv", index=False
    )


if __name__ == "__main__":
    main()
