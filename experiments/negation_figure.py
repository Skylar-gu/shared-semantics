"""Show directional asymmetry and the random angle controls on the same panel."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("reports/evidence/negation")
INK = "#153348"
MUTED = "#50677a"
TEAL = "#00776f"
BLUE = "#3159b0"
ORANGE = "#b9471c"


def plot():
    df = pd.read_csv(OUT / "causal.csv").set_index(["language", "arm"])
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 6.45))
    fig.subplots_adjust(left=0.237, right=0.965, top=0.712, bottom=0.22, wspace=0.16)
    fig.text(
        0.035,
        0.927,
        "QWEN 2.5–14B     /     BLOCK 20",
        color=TEAL,
        weight="bold",
        fontsize=11,
    )
    fig.text(
        0.035,
        0.847,
        "Can the remaining seeing signal flip the answer both ways?",
        color=INK,
        fontsize=20,
        weight="bold",
    )
    fig.text(
        0.035,
        0.788,
        "Each row shows the share of initially correct answers flipped to the intended box. The two edit directions are scored separately.",
        color=MUTED,
        fontsize=11.5,
    )
    arms = [
        ("seeing", "Original seeing edit"),
        ("minus_liking", "Remove liking only"),
        ("minus_mean", "Remove 32-verb mean"),
        ("angle_control", "Matched random rotation"),
        ("minus_mean_scaled", "Remove mean, restore length"),
        ("negation", "32-verb mean alone"),
        ("random_difference", "Random verb difference"),
    ]
    for col, (l, name) in enumerate(
        zip(("en", "fr", "zh"), ("English", "French", "Mandarin"), strict=True)
    ):
        ax = axes[col]
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=7, colors=MUTED, labelsize=10)
        ax.set_axisbelow(True)
        ax.set_title(name, loc="left", weight="bold", color=INK, fontsize=14, pad=9)
        ax.set_xlim(-0.025, 1.12)
        ax.set_ylim(-0.5, len(arms) - 0.5)
        ax.set_xticks(np.arange(0, 1.01, 0.25), ["0%", "25%", "50%", "75%", "100%"])
        ax.set_yticks(
            range(len(arms)),
            [k[1] for k in arms[::-1]] if col == 0 else [""] * len(arms),
        )
        ax.grid(axis="x", color="#dce4ec")
        for i, (arm, _) in enumerate(arms):
            y = len(arms) - 1 - i
            r = df.loc[(l, arm)]
            if arm == "minus_mean":
                ax.axhspan(y - 0.47, y + 0.47, color="#eaf4f3", zorder=-1)
            for metric, color, dy, label in [
                ("add", BLUE, 0.155, "Missed → saw"),
                ("remove", ORANGE, -0.155, "Saw → missed"),
            ]:
                x = r[metric] / r[metric + "_n"]
                ax.hlines(y + dy, 0, x, color=color, lw=3)
                ax.scatter(
                    x,
                    y + dy,
                    s=37,
                    color=color,
                    zorder=3,
                    label=label if i == 0 else None,
                )
                ax.text(
                    x + 0.038,
                    y + dy,
                    f"{x:.0%}",
                    color=color,
                    ha="left",
                    va="center",
                    fontsize=8.5,
                    weight="bold",
                )
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        ncol=2,
        loc="lower left",
        bbox_to_anchor=(0.027, 0.1),
        frameon=False,
        labelcolor=INK,
        fontsize=11,
    )
    fig.text(
        0.035,
        0.037,
        "Each language has 56 changed story pairs. Eligible trials for missed → saw number 55, 54 and 53. Saw → missed has 56 in each language.\nThe random rotation matches the length and angle of the remaining edit. This figure uses the original draw. Eight further draws are reported separately.",
        fontsize=10,
        color=MUTED,
        linespacing=1.5,
    )
    for ext in ["pdf", "png"]:
        fig.savefig(OUT / f"directions.{ext}", dpi=155)


def paired_plot():
    data = pd.read_csv(OUT / "rotation-gaps.csv")
    fig, ax = plt.subplots(figsize=(10.8, 5.3))
    fig.subplots_adjust(left=0.16, right=0.94, top=0.712, bottom=0.29)
    fig.text(
        0.04,
        0.91,
        "QWEN 2.5–14B     /     OBSERVER CONTROL STUDY",
        color=TEAL,
        weight="bold",
        fontsize=10,
    )
    fig.text(
        0.04,
        0.824,
        "How much did removing negation cost beyond a random change?",
        color=INK,
        fontsize=15,
        weight="bold",
    )
    fig.text(
        0.04,
        0.761,
        "Extra successful flips with random rotations, in percentage points. Both edits turn by the same angle.",
        color=MUTED,
        fontsize=11,
    )
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#dce4ec")
    ax.axvline(0, color=MUTED, lw=1)
    ax.tick_params(length=0, pad=8, colors=MUTED, labelsize=11)
    ax.set_yticks([2, 1, 0], ["English", "French", "Mandarin"])
    xmax = max(10, int(np.ceil(10 * data.hi.max())) * 10)
    xmin = min(-5, int(np.floor(10 * data.lo.min())) * 10)
    ax.set_xlim(xmin, xmax + 5)
    ax.set_ylim(-0.48, 2.48)
    for i, lang in enumerate(("en", "fr", "zh")):
        for dy, test, color, label in [
            (0.16, "minus_mean", TEAL, "Reduced length"),
            (-0.16, "minus_mean_scaled", BLUE, "Original length restored"),
        ]:
            row = data[(data.language == lang) & (data.test == test)].iloc[0]
            y = 2 - i + dy
            ax.hlines(y, row.lo * 100, row.hi * 100, color=color, lw=2)
            ax.scatter(
                row.gap * 100,
                y,
                color=color,
                s=62,
                zorder=3,
                label=label if not i else None,
            )
            ax.text(
                row.hi * 100 + 0.6,
                y,
                f"{row.gap * 100:+.1f}",
                color=color,
                weight="bold",
                va="center",
                fontsize=10,
            )
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(-0.17, -0.39),
        ncol=2,
        frameon=False,
        labelcolor=INK,
        fontsize=10,
    )
    fig.text(
        0.04,
        0.05,
        "Each comparison averages eight random directions on the same stories. Bars show 95% paired bootstrap intervals over 28 linked\nhistory pairs in each language, holding the random directions fixed. Positive values mean removing negation cost more flips.",
        color=MUTED,
        fontsize=9.4,
        linespacing=1.5,
    )
    fig.savefig(OUT / "rotation-gaps.png", dpi=155)


if __name__ == "__main__":
    plot()
    paired_plot()
