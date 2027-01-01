"""Combine pretraining screens, paired witness controls and intervention evidence."""

import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("runs")
OUT = Path("reports/evidence/development")
LANGUAGES = {"en": "English", "fr": "French", "zh": "Mandarin"}
AGES = {"early": "210B", "apertus": "15T"}


def records(paths):
    rows = [r for f in sorted(paths) for r in json.loads(f.read_text())]
    table = pd.DataFrame(rows).set_index("render_id")
    if not table.index.is_unique:
        raise ValueError("Repeated render")
    return table


def collect():
    for name, file in (
        ("after", "after.csv"),
        ("witness", "scores.csv"),
        ("probe", "probe_metrics.parquet"),
    ):
        folders = {"after": "exchange", "witness": "witness", "probe": "proposal"}
        frames = []
        for ckpt in list(AGES) + (["bloom"] if name == "probe" else []):
            path = ROOT / (folders[name] + "-" + ckpt) / file
            frame = (
                pd.read_parquet(path) if file.endswith("parquet") else pd.read_csv(path)
            )
            frames.append(frame.assign(checkpoint=ckpt))
        combined = pd.concat(frames, ignore_index=True)
        if name == "probe":
            combined.to_parquet(OUT / "all-probes.parquet", index=False)
        else:
            combined.to_csv(OUT / file, index=False)
    folder = ROOT / "exchange-apertus"
    archived = records((ROOT / "proposal-apertus" / "answers").glob("*.json"))
    clean = records(folder.glob("clean-*.json"))
    comparison = clean[["language", "world_id", "query", "pred", "margin"]].join(
        archived[["pred", "margin"]], suffixes=("", "_original")
    )
    if comparison.isna().any().any() or len(clean) != 1152:
        raise ValueError("Missing comparisons")
    comparison[comparison.pred != comparison.pred_original].to_csv(
        OUT / "batch-differences.csv"
    )
    within = pd.read_csv(folder / "within.csv")
    within.to_csv(OUT / "within.csv", index=False)
    details = []
    for arm in ["swap", "same", "random"]:
        arm_data = records(folder.glob(f"{arm}-*.json")).loc[clean.index]
        obs = clean[clean["query"] == "observer"].copy()
        obs["eligible"] = obs.groupby(["language", "world_id"]).correct.transform("all")
        obs["after"] = arm_data.margin
        obs["changed"] = obs.pred != arm_data.pred.loc[obs.index]
        obs["arm"] = arm
        for lang, g in obs.groupby("language"):
            ref = within[(within.language == lang) & (within.arm == arm)].iloc[0]
            eligible = g[g.eligible]
            if len(eligible) != ref.eligible or eligible.changed.sum() != ref.flips:
                raise ValueError("Swap recount failed")
        details.append(
            obs[
                [
                    "arm",
                    "language",
                    "visible",
                    "world_id",
                    "eligible",
                    "changed",
                    "margin",
                    "after",
                ]
            ]
        )
    pd.concat(details).to_csv(OUT / "exchange-details.csv")


def contrast():
    paired = []
    for ckpt in AGES:
        table = pd.read_parquet(ROOT / ("witness-" + ckpt) / "predictions.parquet")
        if len(table) != 1152 or not table.render_id.is_unique:
            raise ValueError("Incomplete witness panel")
        paired.append(table.assign(checkpoint=ckpt))
    data = pd.concat(paired, ignore_index=True)
    data.to_parquet(OUT / "witness-predictions.parquet", index=False)
    flags = ["story_visible", "query_visible", "correct"]
    result = []
    for lang, g in data.groupby("language"):
        means = g.groupby(["world_id", "checkpoint"])[flags].mean().unstack()
        if len(means) != 96 or means.isna().any().any():
            raise ValueError("Missing world")

        def estimate(name, delta, lang=lang):
            draws = np.random.default_rng(30).choice(delta, (5000, len(delta))).mean(1)
            lo, hi = np.quantile(draws, [0.025, 0.975])
            return {
                "language": lang,
                "contrast": name,
                "difference": delta.mean(),
                "lo": lo,
                "hi": hi,
            }

        for ckpt in AGES:
            result.append(
                estimate(
                    "query-minus-story-" + ckpt,
                    means["query_visible", ckpt] - means["story_visible", ckpt],
                )
            )
        for metric in flags:
            result.append(
                estimate(
                    "late-minus-early-" + metric,
                    means[metric, "apertus"] - means[metric, "early"],
                )
            )
    pd.DataFrame(result).to_csv(OUT / "witness-differences.csv", index=False)
    projected = pd.read_csv(ROOT / "verify-exchange" / "verification.csv")
    if len(projected) != 1152 or not projected.render_id.is_unique:
        raise ValueError("Incomplete projection audit")
    projected.to_csv(OUT / "projection-audit.csv", index=False)


def plot():
    data = pd.read_csv(OUT / "readout.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), sharex=True, sharey=True)
    colors = {"access": "#047769", "belief": "#9d3566", "composed": "#435bb6"}
    labels = {
        "access": "Saw the move",
        "belief": "Believed location",
        "composed": "External rule",
    }
    for i, lang in enumerate(["fr", "zh"]):
        for j, (age, age_label) in enumerate(AGES.items()):
            ax = axes[i, j]
            g = data[
                (data.checkpoint == age)
                & (data.template == "explicit")
                & (data.language == lang)
            ].sort_values("layer")
            if list(g.layer) != list(range(32)):
                raise ValueError("Missing layers")
            ax.axhline(50, color="#606875", linestyle="--", linewidth=1)
            ax.axvline(15, color="#a4acb5", linestyle=":", linewidth=1)
            for key, color in colors.items():
                ax.plot(g.layer, 100 * g[key], lw=2, color=color, label=labels[key])
                ax.scatter(
                    [15],
                    [100 * g.loc[g.layer == 15, key].item()],
                    color=color,
                    s=22,
                    zorder=4,
                )
            ax.set_title(
                f"{LANGUAGES[lang]}   ·   {age_label} training tokens",
                loc="left",
                fontsize=11,
            )
            ax.set(
                ylim=(20, 105),
                xlim=(-0.5, 31.5),
                xticks=[0, 5, 10, 15, 20, 25, 31],
                yticks=[25, 50, 75, 100],
            )
            ax.spines[["right", "top"]].set_visible(False)
            if j == 0:
                ax.set_ylabel("Accuracy (%)")
            if i == 1:
                ax.set_xlabel("Decoder block")
    fig.suptitle(
        "What can an English classifier read before the question?",
        x=0.085,
        y=0.98,
        ha="left",
        fontsize=15,
        weight="bold",
    )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper left",
        bbox_to_anchor=(0.075, 0.94),
        ncol=3,
        frameon=False,
    )
    fig.subplots_adjust(
        left=0.085, right=0.97, top=0.81, bottom=0.15, hspace=0.32, wspace=0.13
    )
    fig.text(
        0.085,
        0.028,
        "Apertus 8B   ·   96 paired histories per panel   ·   Dots mark block 15   ·   The external rule combines two predictions.",
        fontsize=9,
    )
    fig.savefig(OUT / "depth.png", dpi=160)
    plt.close(fig)


def transport():
    path = OUT.parent / "iteration"
    t = pd.read_csv(path / "transport_summary.csv")
    c = pd.read_csv(path / "signed-controls.csv")
    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    for ax, title, method in zip(
        axes,
        ["English basis", "Fitted map", "Sign + mean length"],
        ["native", "mapped", "control"],
        strict=True,
    ):
        m = np.full((3, 3), np.nan)
        for i, s in enumerate(LANGUAGES):
            for j, r in enumerate(LANGUAGES):
                if method == "control":
                    if i == j:
                        continue
                    a = c[(c.direction == s + "-" + r) & (c.arm == "mean_length")].iloc[
                        0
                    ]
                    hits, n = a.matched_control, a.n_eligible
                else:
                    a = t[t.arm == (s + "-" + r + "-" + method)].iloc[0]
                    hits, n = a.eligible_hits, a.eligible
                m[i, j] = hits / n
                ax.text(
                    j,
                    i,
                    f"{hits}/{n}",
                    ha="center",
                    va="center",
                    color="white" if hits / n > 0.58 else "#0a2542",
                    fontsize=10,
                )
        ax.imshow(m, cmap="Blues", vmin=0, vmax=1)
        ax.set_title(title, fontsize=11)
        codes = [k.upper() for k in LANGUAGES]
        ax.set_xticks(range(3), codes)
        ax.set_yticks(range(3), codes)
        ax.set_xlabel("Recipient")
        ax.tick_params(length=0)
        ax.spines[:].set_visible(False)
    axes[0].set_ylabel("Source")
    fig.suptitle(
        "Qwen development edits   ·   correct observer answers / eligible edits",
        fontsize=13,
        weight="bold",
    )
    fig.subplots_adjust(top=0.8, bottom=0.21, left=0.07, right=0.97, wspace=0.21)
    fig.text(
        0.07,
        0.035,
        "French and Mandarin fail the English-basis within-language control. The sign control has no individual donor.",
        fontsize=9,
    )
    fig.savefig(path / "transport.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    plot()
    transport()
    collect()
    contrast()
