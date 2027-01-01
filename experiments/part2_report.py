"""Recount paired Part 2 effects directly from saved logits, then export figures."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("reports/evidence/part2")
NAMES = {"en": "English", "fr": "French", "zh": "Mandarin"}
PALETTE = ["#185c75", "#e59a36", "#745992"]


def effect(values):
    """Paired estimate with rows grouped by independent donor/recipient or world ID."""
    blocks = values.groupby(level=0).sum().to_numpy(dtype=float)
    samples = np.random.default_rng(30).choice(len(blocks), (5000, len(blocks)))
    counts = blocks[samples].sum(1)
    draws = counts[counts[:, 1] > 0]
    if not len(draws):
        return {"clusters": len(blocks), "estimate": None, "lo": None, "hi": None}
    lo, hi = np.quantile(draws[:, 0] / draws[:, 1], [0.025, 0.975])
    num, den = blocks.sum(0)
    return {"clusters": len(blocks), "estimate": num / den, "lo": lo, "hi": hi}


def check(directory):
    status = json.loads((directory / "status.json").read_text())
    import hashlib

    manifest = json.loads((directory / "manifest.json").read_text())
    if (
        status["manifest"]
        != hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    ):
        raise ValueError(f"Manifest mismatch in {directory}")
    return status


def gain():
    path = Path("runs/gain-15t")
    status = check(path)
    summary = pd.read_csv(path / "curve.csv")
    df = pd.concat([pd.read_parquet(f) for f in sorted(path.glob("*.parquet"))])
    if len(df) != status["rows"] or df.duplicated(["render_id", "arm", "gain"]).any():
        raise ValueError("Invalid gain records")
    x = df[df["query"] == "observer"].copy()
    clean = x[x.arm == "clean"].set_index("render_id")
    clean["eligible"] = clean.groupby(["language", "world_id"]).correct.transform("all")
    stats = []
    for (lang, scale), group in x[x.arm == "swap"].groupby(["language", "gain"]):
        swap = group.set_index("render_id")
        e = clean.loc[swap.index]
        r = (
            x[(x.arm == "random") & (x.gain == scale)]
            .set_index("render_id")
            .loc[swap.index]
        )
        record = summary.query(
            "language==@lang and arm=='swap' and gain==@scale and split=='all'"
        ).iloc[0]
        if (
            e.eligible.sum() != record.eligible
            or (e.eligible & (swap.margin < 0)).sum() != record.wins
            or not np.isclose(
                (e.margin - swap.margin)[e.eligible].mean(), record.margin_shift
            )
        ):
            raise ValueError("Gain recount failed")
        delta = (r.margin - swap.margin)[e.eligible]
        data = pd.DataFrame(
            {"delta": delta.to_numpy(), "n": 1}, index=e.world_id[e.eligible]
        )
        stats.append(
            {
                "language": lang,
                "gain": scale,
                "observer_n": len(e),
                "flipped": int(((swap.after > 0) != (swap.before > 0)).sum()),
                "eligible": int(e.eligible.sum()),
                "strict_success": int(record.wins),
                "mean_gain_vs_clean": record.margin_shift,
                "mean_random_vs_clean": float((e.margin - r.margin)[e.eligible].mean()),
                **effect(data),
            }
        )
    pd.DataFrame(stats).to_csv(OUT / "gain-margin-vs-random.csv", index=False)
    copyfile(path / "curve.csv", OUT / "gain-15t.csv")
    df.to_parquet(OUT / "gain-predictions.parquet", index=False)


def qwen_rows(path, arm):
    rows = [
        row
        for f in sorted(path.glob(f"{arm}_[0-9]*.json"))
        for row in json.loads(f.read_text())
    ]
    if len(rows) != 448:
        raise ValueError(f"Incomplete {path} {arm}")
    table = pd.DataFrame(rows)
    if table.render_id.duplicated().any():
        raise ValueError("Duplicate prompt")
    win = []
    for row in rows:
        scores = row["logits"]
        idx = row["codes"].index(row["cf_gold"])
        win.append(scores[idx] > max(scores[:idx] + scores[idx + 1 :]))
    table["strict"] = win
    t = table[table["query"] == "observer"].copy()
    c = table[table["query"] != "observer"]
    controls = c.pred.eq(c.clean).groupby([c.world_id, c.visible]).all()
    t["joint"] = (
        t.strict
        & controls.loc[list(zip(t.world_id, t.visible, strict=True))].to_numpy()
    )
    t["valid"] = t.clean.eq(t.gold) & t.donor_ok
    t["cluster"] = t[["world_id", "donor"]].min(axis=1)
    return t.set_index("render_id").sort_index()


def components():
    path = Path("runs/components")
    if not check(path)["complete"]:
        raise ValueError("Unfinished arms")
    summary = pd.read_csv(path / "summary.csv")
    peer = Path("runs/qwen-gain")
    add_peer = (peer / "status.json").exists() and check(peer).get("complete", False)
    effects = []
    data = []
    for lang in NAMES:
        parts = {}
        for row in summary[summary.language == lang].itertuples():
            d = qwen_rows(path / lang, row.arm)
            if (
                d.strict & d.valid
            ).sum() != row.strict or d.valid.sum() != row.eligible:
                raise ValueError("Component recount failed")
            parts[row.arm] = d
        if add_peer:
            for a in ["peer", "peer_matched"]:
                parts[a] = qwen_rows(peer / lang / "fresh", a)
        ref = parts["full"]
        for arm, d in parts.items():
            if not d[
                ["prompt_checksum", "valid", "cf_gold", "clean", "cluster"]
            ].equals(ref[["prompt_checksum", "valid", "cf_gold", "clean", "cluster"]]):
                raise ValueError("Unmatched predictions")
            data.append(d.reset_index())
            for other in ["full", "random", "shared_matched", "residual_matched"]:
                for metric in ["strict", "joint"]:
                    delta = (
                        d[metric].astype(int) - parts[other][metric].astype(int)
                    ) * ref.valid
                    z = pd.DataFrame(
                        {"delta": delta.to_numpy(), "n": ref.valid.to_numpy()},
                        index=ref.cluster,
                    )
                    effects.append(
                        {
                            "language": lang,
                            "arm": arm,
                            "reference": other,
                            "metric": metric,
                            "eligible": int(d.valid.sum()),
                            "hits": int((d[metric] & ref.valid).sum()),
                            "gains": int((delta > 0).sum()),
                            "losses": int((delta < 0).sum()),
                            **effect(z),
                        }
                    )
    pd.concat(data).to_parquet(OUT / "component-observers.parquet", index=False)
    table = pd.DataFrame(effects)
    table.to_csv(OUT / "component-effects.csv", index=False)
    for f in ["geometry.json", "summary.csv"]:
        copyfile(path / f, OUT / ("components-" + f))
    if add_peer:
        copyfile(peer / "curve.csv", OUT / "qwen-gain.csv")
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.7), sharey=True)
    labels = {
        "full": "Original edit",
        "shared": "Common",
        "residual": "Remainder",
        "shared_matched": "Common, rescaled",
        "residual_matched": "Remainder, rescaled",
    }
    if add_peer:
        labels.update(peer="Other languages", peer_matched="Other languages, rescaled")
    labels["random"] = "Random"
    colors = (
        ["#193c53", "#14796e", "#ad5f26", "#14796e", "#ad5f26"]
        + (["#805793"] * 2 if add_peer else [])
        + ["#abb8c0"]
    )
    for ax, (lang, name) in zip(axes, NAMES.items(), strict=True):
        t = (
            table.query("language==@lang and metric=='strict' and reference=='full'")
            .set_index("arm")
            .loc[list(labels)]
        )
        y = np.arange(len(t))
        prop = t.hits / t.eligible
        ax.barh(y, prop, color=colors, height=0.62)
        for k, r in enumerate(t.itertuples()):
            ax.text(
                prop.iloc[k] + 0.025,
                k,
                f"{r.hits}/{r.eligible}",
                va="center",
                fontsize=9,
            )
        ax.set_yticks(y, list(labels.values()))
        ax.set_xlim(0, 1.35)
        ax.set_xticks([0, 0.5, 1.0], ["0", "50%", "100%"])
        ax.set_title(name, loc="left", weight="bold")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="both", length=0)
        ax.axvline(1, color="#808080", alpha=0.4, lw=0.8, zorder=0)
    axes[0].invert_yaxis()
    fig.suptitle(
        "Qwen 14B   ·   Strict counterfactual wins on eligible one-move edits",
        fontsize=14,
        weight="bold",
        y=0.98,
    )
    fig.subplots_adjust(left=0.215, right=0.985, top=0.81, bottom=0.18, wspace=0.06)
    fig.text(
        0.215,
        0.045,
        "Rescaled edits have the same total length as the original edit. Each language uses its own donor contrasts.",
        fontsize=9,
    )
    fig.savefig(OUT / "components.png", dpi=155)
    plt.close(fig)


def localize():
    path = Path("runs/part2-15t")
    check(path)
    for f in [
        "localize-behavior.csv",
        "fit-behavior.csv",
        "scan.csv",
        "dev-behavior.csv",
        "dev-edits.csv",
    ]:
        copyfile(path / f, OUT / f)
    scan = pd.read_csv(path / "scan.csv")
    effects = []
    raw = []
    for lang in NAMES:

        def panel(key, lang=lang):
            t = pd.read_parquet(path / f"dev-{lang}-{key}.parquet")
            raw.append(t.assign(arm=key))
            return t.set_index("render_id").sort_index()

        clean = panel("clean")
        alternative = panel("paired")
        random = panel("random")
        if not (
            clean.prompt_checksum.equals(random.prompt_checksum)
            and clean.prompt_checksum.equals(alternative.prompt_checksum)
        ):
            raise ValueError("Unmatched development panels")
        mask = clean["query"].isin(["observer", "other"])
        pair = (
            clean.groupby(["world_id", "last", "query"]).correct.transform("all") & mask
        )
        for metric, valid in [
            ("eligible", pair),
            (
                "clean_strict",
                mask
                & (clean.margin > 0)
                .groupby([clean.world_id, clean["last"], clean["query"]])
                .transform("all"),
            ),
            ("all", mask),
        ]:
            delta = (
                (alternative.margin < 0).astype(int) - (random.margin < 0).astype(int)
            ) * valid
            records = pd.DataFrame(
                {"delta": delta.to_numpy(), "valid": valid.to_numpy()},
                index=clean.world_id,
            )
            effects.append(
                {
                    "language": lang,
                    "metric": metric,
                    "cases": int(valid.sum()),
                    "paired": int(((alternative.margin < 0) & valid).sum()),
                    "random": int(((random.margin < 0) & valid).sum()),
                    **effect(records),
                }
            )
    pd.DataFrame(effects).to_csv(OUT / "dev-effects.csv", index=False)
    pd.concat(raw, ignore_index=True).to_parquet(
        OUT / "dev-predictions.parquet", index=False
    )
    fig, axes = plt.subplots(1, 3, figsize=(11.4, 4.25), sharey=True)
    for ax, (lang, name) in zip(axes, NAMES.items(), strict=True):
        for (site, label), color in zip(
            [
                ("clause", "Both observation sentences"),
                ("changed", "Changed name tokens"),
                ("end", "Final punctuation"),
            ],
            PALETTE,
            strict=True,
        ):
            d = scan[(scan.language == lang) & (scan.site == site)].sort_values("layer")
            ax.plot(
                d.layer,
                100 * d.wins / d.eligible,
                "o-",
                color=color,
                label=label,
                lw=2,
                ms=4,
            )
        ax.set_title(
            f"{name}   ·   {d.eligible.iloc[0]} eligible", loc="left", fontsize=11
        )
        ax.set(xlabel="Decoder block", xticks=list(d.layer), ylim=(-4, 104))
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=0.22)
    axes[0].set_ylabel("Strict counterfactual wins (%)")
    fig.suptitle(
        "Apertus 15T   ·   Which parts of the story can change the answer?",
        x=0.08,
        y=0.99,
        ha="left",
        fontsize=14,
        weight="bold",
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.07, 0.92),
        ncol=3,
        frameon=False,
    )
    fig.subplots_adjust(left=0.08, right=0.985, top=0.72, bottom=0.22, wspace=0.15)
    fig.text(
        0.08,
        0.035,
        "Same story, swapped witness names. Only questions with both unedited answers correct enter each curve.",
        fontsize=9,
    )
    fig.savefig(OUT / "localize.png", dpi=155)
    plt.close(fig)


def clause():
    path = Path("runs/one-clause")
    status = check(path)
    summary = pd.read_csv(path / "clause.csv")
    df = pd.concat([pd.read_parquet(f) for f in sorted(path.glob("*.parquet"))])
    if df.duplicated(["render_id", "arm", "layer", "gain"]).any():
        raise ValueError("Duplicate intervention record")
    checks = []
    for lang, selection in status["selected"].items():
        donors = json.loads((path / f"{lang}-donors.json").read_text())
        ok = {r["idx"] for r in donors} - {r["idx"] for r in donors if not r["correct"]}
        if len(ok) != selection["donor_pairs"]:
            raise ValueError("Donor behavior mismatch")
        donor_table = pd.DataFrame(donors).drop(columns="ids")
        donor_table.to_csv(OUT / f"one-clause-{lang}-donors.csv", index=False)
        panel = df[
            (df.language == lang) & (df.split == "check") & (df["query"] == "observer")
        ]
        clean = panel[panel.arm == "clean"].set_index("render_id")
        eligible = clean.groupby("world_id").correct.transform("all")
        for arm in ["swap", "random", "reverse", "same"]:
            alt = (
                panel[(panel.arm == arm) & (panel.gain == selection["gain"])]
                .set_index("render_id")
                .loc[clean.index]
            )
            ref = summary[
                (summary.language == lang)
                & (summary.split == "check")
                & (summary.arm == arm)
                & (summary.gain == selection["gain"])
            ].iloc[0]
            strict = alt.margin < 0
            valid = clean.correct & clean.idx.isin(ok)
            if (
                int((eligible & strict).sum()) != ref.wins
                or int((valid & strict).sum()) != ref.donor_wins
            ):
                raise ValueError("Unexpected counterfactual count")
            for label, mask in [("paired", eligible), ("donor_valid", valid)]:
                data = pd.DataFrame(
                    {"wins": (strict & mask).to_numpy(), "n": mask.to_numpy()},
                    index=clean.idx,
                )
                checks.append(
                    {
                        "language": lang,
                        "arm": arm,
                        "metric": label,
                        "eligible": int(mask.sum()),
                        "wins": int((strict & mask).sum()),
                        **effect(data),
                    }
                )
    pd.DataFrame(checks).to_csv(OUT / "one-clause-check.csv", index=False)
    copyfile(path / "clause.csv", OUT / "one-clause.csv")
    df.to_parquet(OUT / "one-clause-predictions.parquet", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    panel = summary[summary.split == "select"]
    for lang, color in zip(("en", "fr"), PALETTE[:2], strict=True):
        t = panel[panel.language == lang]
        for ax, xname, subset in [
            (axes[0], "layer", t[t.gain == 1]),
            (axes[1], "gain", t[t.layer == 7]),
        ]:
            selected = subset.sort_values(xname)
            x = selected[xname]
            ax.plot(
                x,
                100 * selected.wins / selected.eligible,
                marker="o",
                color=color,
                lw=2.2,
                label=NAMES[lang] + " wins",
            )
            ax.plot(
                x,
                100 * selected.mover / selected.n,
                marker="s",
                ms=4,
                color=color,
                ls="--",
                lw=1.5,
                label=NAMES[lang] + " mover stable",
            )
            ax.set(ylim=(-4, 105), xticks=list(x))
            ax.grid(axis="y", alpha=0.22)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Percent")
    axes[0].set_xlabel("Decoder block at 1×")
    axes[1].set_xlabel("Gain at block 7")
    axes[1].axhline(90, ls=":", color="#585858", lw=1)
    fig.suptitle(
        "Apertus 15T   ·   One witness, four observation tokens",
        x=0.075,
        y=0.99,
        ha="left",
        fontsize=14,
        weight="bold",
    )
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.065, 0.92),
        ncol=4,
        frameon=False,
    )
    fig.subplots_adjust(left=0.075, right=0.98, top=0.75, bottom=0.22, wspace=0.16)
    fig.text(
        0.075,
        0.03,
        "Selection panel. Strict wins among eligible edits. Mover stability across all edits. The dotted line marks 90% stability.",
        fontsize=9,
    )
    fig.savefig(OUT / "one-clause.png", dpi=155)
    plt.close(fig)


def donor_check():
    path = Path("runs/one-donors")
    check(path)
    all_data = []
    rows = []
    for lang in ["en", "fr"]:
        base = pd.read_parquet(
            Path("runs/one-clause") / f"{lang}-check-clean-0-15.parquet"
        )
        obs = base[base["query"] == "observer"].set_index(["world_id", "visible"])
        paired = obs.correct.groupby(level=0).transform("all")
        for arm in ["swap", "same"]:
            trial = pd.concat(
                [pd.read_parquet(f) for f in path.glob(f"{lang}-{arm}-*.parquet")]
            )
            if (
                len(trial) != 4608
                or not trial.groupby("render_id").idx.nunique().eq(16).all()
            ):
                raise ValueError("Missing or repeated donor")
            all_data.append(trial)
            clean = base.set_index("render_id").loc[trial.render_id]
            if clean.prompt_checksum.tolist() != trial.prompt_checksum.tolist():
                raise ValueError("Prompt alignment")
            trial["stable"] = trial.pred.to_numpy() == clean.pred.to_numpy()
            keys = ["world_id", "visible", "idx"]
            stable = trial.pivot(index=keys, columns="query", values="stable")
            margin = (
                trial[trial["query"] == "observer"]
                .set_index(keys)
                .margin.reindex(stable.index)
            )
            out = stable.copy()
            out["eligible"] = paired.loc[stable.index.droplevel("idx")].to_numpy()
            out["wins"] = margin < 0
            out["ties"] = margin == 0
            out["joint"] = out.wins & out.mover & out.physical
            for key, sub in [("all", out), *out.groupby(level="idx")]:
                e = sub[sub.eligible]
                by_prompt = e.groupby(level=[0, 1])
                paired_worlds = e.groupby(level=0).wins.all()
                counts = pd.DataFrame(
                    {"wins": e.wins.to_numpy(), "eligible": 1},
                    index=e.index.get_level_values(0),
                )
                rows.append(
                    {
                        "language": lang,
                        "arm": arm,
                        "donor": key,
                        "n": len(sub),
                        "eligible": len(e),
                        "strict": e.wins.sum(),
                        "ties": e.ties.sum(),
                        "joint": e.joint.sum(),
                        "observer_stable": sub.observer.sum(),
                        "mover_stable": sub.mover.sum(),
                        "physical_stable": sub.physical.sum(),
                        "recipient_n": by_prompt.ngroups,
                        "wins_all_donors": by_prompt.wins.all().sum(),
                        "wins_both_all_donors": paired_worlds.sum(),
                        "joint_all_donors": by_prompt.joint.all().sum(),
                        **effect(counts),
                    }
                )
    pd.DataFrame(rows).to_csv(OUT / "donors.csv", index=False)
    pd.concat(all_data, ignore_index=True).to_parquet(
        OUT / "donor-predictions.parquet", index=False
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stages",
        nargs="+",
        choices=["gain", "components", "localize", "clause", "donor-check"],
    )
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True, parents=True)
    for item in args.stages:
        {
            "gain": gain,
            "components": components,
            "localize": localize,
            "clause": clause,
            "donor-check": donor_check,
        }[item]()
