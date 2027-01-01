"""Linked development analysis of French stationary-object errors."""

import argparse
import hashlib
import json
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd

DONORS = ("en", "fr", "zh")
EDITS = (*DONORS, "fixed", "same", "random")
FACTORS = ("moved", "stationary", "observer", "shared")
KEY = ["parent", *FACTORS, "visible"]
PARENT = Path("runs/qwen-holdout-a100-v1")


def assemble(run, parent):
    worlds, links, panel = json.loads((run / "panel.json").read_text())
    status = json.loads((run / "status.json").read_text())
    if not status["complete"] or status["rows"] != 21504:
        raise ValueError("Incomplete run")
    t = pd.read_parquet(run / "predictions.parquet")
    if len(t) != 21504 or set(t.arm) != {"clean", *EDITS}:
        raise ValueError("Unexpected rows")
    groups = {a: d.set_index("prompt_checksum") for a, d in t.groupby("arm")}
    base = {r["prompt_checksum"] for r in panel}
    if any(not g.index.is_unique or set(g.index) != base for g in groups.values()):
        raise ValueError("Unmatched prompts")
    checks = {
        (r["world_id"], r["visible"], r["query"]): r["prompt_checksum"] for r in panel
    }
    original = json.loads((parent / "recipient-fr-panel.json").read_text())[0]
    donor_pass = {}
    for lang in DONORS:
        records = pd.DataFrame(
            json.loads((parent / f"donor-{lang}-clean.json").read_text())
        )
        donor_pass[lang] = records.groupby("world_id").margin.min().gt(0).to_dict()
    cases = []
    for w in worlds:
        wid = w["world_id"]
        parent_id = int(w["parent"][-3:])
        e = w["variants"]["0"]["events"][0]
        origin = w["initial"][e["object"]]
        code = w["codes"][w["choice_order"].index(origin)]
        original_dest = original[parent_id]["variants"]["0"]["events"][0]["destination"]
        anchor = (
            not any(w["factors"][k] for k in FACTORS[:3])
            and e["destination"] == original_dest
        )
        for visible in (False, True):
            key = checks[wid, visible, "unrelated"]
            other = checks[wid, not visible, "unrelated"]
            target = checks[wid, visible, "observer"]
            d = links[wid]
            row = {
                "parent": parent_id,
                **w["factors"],
                "visible": visible,
                "anchor": anchor,
                "world_id": wid,
                "origin": code,
                "control_gold": groups["clean"].at[key, "gold"],
                "natural": groups["clean"].at[other, "pred"],
                "control_pair": min(
                    groups["clean"].at[other, "margin"],
                    groups["clean"].at[key, "margin"],
                )
                > 0,
                "clean": groups["clean"].at[key, "pred"],
                "clean_margin": groups["clean"].at[key, "margin"],
                "target_clean": groups["clean"].at[target, "margin"] > 0,
                "target_pair": groups["clean"].at[
                    checks[wid, not visible, "observer"], "margin"
                ]
                > 0,
                "eligible": all(donor_pass[k][d] for k in DONORS)
                and groups["clean"].at[target, "margin"] > 0,
            }
            if row["control_gold"] != groups["clean"].at[other, "gold"]:
                raise ValueError("Changing control gold")
            for arm in ("clean", *EDITS):
                values = np.sort(groups[arm].at[key, "logits"])
                row[arm + "_tied"] = values[-1] == values[-2]
            for arm in EDITS:
                g = groups[arm]
                opposite = g.at[checks[wid, not visible, "observer"], "gold"]
                logits = g.at[target, "logits"]
                codes = g.at[target, "codes"]
                j = list(codes).index(opposite)
                row[arm] = g.at[key, "pred"]
                row[arm + "_margin"] = g.at[key, "margin"]
                row[arm + "_win"] = logits[j] > max(
                    logits[k] for k in range(3) if j != k
                )
            cases.append(row)
    data = pd.DataFrame(cases).sort_values(KEY).reset_index(drop=True)
    expected = set(product(range(48, 96), *[(False, True)] * 5))
    if (
        len(data) != len(expected)
        or set(data[KEY].itertuples(index=False, name=None)) != expected
    ):
        raise ValueError("Incomplete factorial grid")
    return data


def annotate(df):
    df = df.copy()
    for arm in EDITS:
        df[arm + "_change"] = df[arm] != df.clean
        df[arm + "_loss"] = (df.clean_margin > 0) & (df[arm + "_margin"] <= 0)
        df[arm + "_repair"] = (df.clean_margin <= 0) & (df[arm + "_margin"] > 0)
    df["natural_change"] = df.clean != df.natural
    df["donor_disagree"] = df[list(DONORS)].nunique(axis=1) > 1
    df["any_change"] = df[[k + "_change" for k in DONORS]].any(axis=1)
    df["common_change"] = df.any_change & ~df.donor_disagree
    df["fixed_disagree"] = df[list(DONORS) + ["fixed"]].nunique(axis=1) > 1
    df["margin_spread"] = df[[k + "_margin" for k in DONORS]].max(axis=1) - df[
        [k + "_margin" for k in DONORS]
    ].min(axis=1)
    if "clean_tied" in df:
        df["tie_free"] = ~df[[a + "_tied" for a in ("clean", *DONORS, "fixed")]].any(
            axis=1
        )
    return df


def summary(g):
    r = {
        "n": len(g),
        "histories": g.parent.nunique(),
        "clean_correct": (g.clean_margin > 0).sum(),
        "natural_change": g.natural_change.sum(),
        "control_pair_attempts": g.control_pair.sum(),
        "any_change": g.any_change.sum(),
        "common_change": g.common_change.sum(),
        "donor_disagree": g.donor_disagree.sum(),
        "fixed_disagree": g.fixed_disagree.sum(),
        "fixed_matches_common": (g.common_change & (g.fr == g.fixed)).sum(),
        "natural_matches_common": (g.common_change & (g.fr == g.natural)).sum(),
        "tie_free": g.tie_free.sum(),
        "tie_free_any": (g.tie_free & g.any_change).sum(),
        "tie_free_common": (g.tie_free & g.common_change).sum(),
        "tie_free_disagree": (g.tie_free & g.donor_disagree).sum(),
        "margin_spread_mean": g.margin_spread.mean(),
        "equal_margin": (g.margin_spread == 0).sum(),
        "eligible": g.eligible.sum(),
        "target_clean": g.target_clean.sum(),
        "target_pairs": (g.target_clean & g.target_pair).sum() // 2,
    }
    for a, b in combinations((*DONORS, "fixed"), 2):
        r[f"{a}_{b}_disagree"] = (g[a] != g[b]).sum()
    for arm in EDITS:
        changes = g[arm + "_change"]
        lost = g[arm + "_loss"]
        repaired = g[arm + "_repair"]
        stats = {
            "change": changes.sum(),
            "loss": lost.sum(),
            "repair": repaired.sum(),
            "lost_to_origin": (lost & (g[arm] == g.origin)).sum(),
            "repair_from_origin": (repaired & (g.clean == g.origin)).sum(),
            "changed_match_natural": (changes & (g[arm] == g.natural)).sum(),
            "control_pair_changes": (changes & g.control_pair).sum(),
            "control_pair_losses": (lost & g.control_pair).sum(),
            "matches_natural": (g[arm] == g.natural).sum(),
            "top_ties": g[arm + "_tied"].sum(),
            "to_origin": (
                changes & (g[arm] == g.origin) & (g.clean == g.control_gold)
            ).sum(),
            "from_origin": (
                changes & (g.clean == g.origin) & (g[arm] == g.control_gold)
            ).sum(),
            "target_all": g[arm + "_win"].sum(),
            "target_eligible": (g[arm + "_win"] & g.eligible).sum(),
        }
        r.update({arm + "_" + k: v for k, v in stats.items()})
    return r


def paired(g, factor, metric, draws):
    """Compare two settings within the same layout, visibility and remaining factors."""
    cols = [x for x in KEY if x != factor]
    z = g.pivot(index=cols, columns=factor, values=metric)
    if z.isna().any().any() or set(z.columns) != {False, True}:
        raise ValueError("Incomplete matched cells")
    a, b = z[False], z[True]
    differences = (b.astype(int) - a.astype(int)).groupby(level="parent").mean()
    boot = draws @ differences.to_numpy() / len(differences)
    lo, hi = np.quantile(boot, [0.025, 0.975])
    return {
        "factor": factor,
        "metric": metric,
        "pairs": len(z),
        "off": a.sum(),
        "on": b.sum(),
        "appears": (~a & b).sum(),
        "disappears": (a & ~b).sum(),
        "persists": (a & b).sum(),
        "difference": differences.mean(),
        "low": lo,
        "high": hi,
    }


def original_followup(df):
    """For each original prompt, change one setting at a time."""
    idx = df.set_index(KEY)
    if not idx.index.is_unique:
        raise ValueError("Repeated cell")
    records = []
    for _, r in df[df.anchor].iterrows():
        for factor in ("baseline", *FACTORS):
            key = tuple(not r[k] if k == factor else r[k] for k in KEY)
            other = idx.loc[key]
            if other.origin != r.origin or other.control_gold != r.control_gold:
                raise ValueError("Unmatched options")
            records.append(
                {
                    "parent": r.parent,
                    "visible": r.visible,
                    "factor": factor,
                    "original_shared": r.shared,
                    "changed_at_baseline": r.fr_change,
                    "same_transition": (r.clean, r.fr) == (other.clean, other.fr),
                    **{
                        k: other[k]
                        for k in (
                            "world_id",
                            "origin",
                            "control_gold",
                            "clean",
                            "natural",
                            "en",
                            "fr",
                            "zh",
                            "fixed",
                            "common_change",
                            "fr_change",
                            "donor_disagree",
                            "tie_free",
                        )
                    },
                }
            )
    return pd.DataFrame(records)


def report(df):
    groups = {"overall": df, "original": df[df.anchor], "new": df[~df.anchor]}
    for k in FACTORS:
        for v in (False, True):
            groups[f"{k}{int(v)}"] = df[df[k] == v]
    overall = [{"group": k, **summary(g)} for k, g in groups.items()]
    cells = [
        {**dict(zip(FACTORS, values, strict=True)), **summary(g)}
        for values, g in df.groupby(list(FACTORS))
    ]
    draws = np.random.default_rng(93).multinomial(48, [1 / 48] * 48, 5000)
    effects = []
    for scope in ("overall", "shared0", "shared1"):
        for factor in FACTORS:
            if scope != "overall" and factor == "shared":
                continue
            for metric in (
                "en_change",
                "fr_change",
                "zh_change",
                "fixed_change",
                "same_change",
                "random_change",
                "natural_change",
                "fr_loss",
                "fr_repair",
                "donor_disagree",
                "common_change",
            ):
                effects.append(
                    {"scope": scope, **paired(groups[scope], factor, metric, draws)}
                )
    return {
        "summary": pd.DataFrame(overall),
        "cells": pd.DataFrame(cells),
        "effects": pd.DataFrame(effects),
        "cases": df,
        "single_changes": original_followup(df),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    tables = report(annotate(assemble(args.run, PARENT)))
    args.out.mkdir(parents=True, exist_ok=False)
    for k, v in tables.items():
        v.to_csv(args.out / (k + ".csv"), index=False)
    hashes = {
        str(k): hashlib.sha256(k.read_bytes()).hexdigest()
        for k in [
            Path(__file__),
            args.run / "predictions.parquet",
            args.run / "panel.json",
            args.run / "manifest.json",
        ]
    }
    (args.out / "hashes.json").write_text(json.dumps(hashes, indent=2) + "\n")
    print(
        tables["summary"][
            [
                "group",
                "n",
                "fr_change",
                "any_change",
                "common_change",
                "donor_disagree",
                "fixed_disagree",
            ]
        ].to_string(index=False)
    )
