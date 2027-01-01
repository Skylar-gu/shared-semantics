"""Visualize every eligible missed-to-seen observer margin."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def draw(source, out):
    data = pd.read_csv(source).query("arm=='minus_mean' and direction=='add'")
    assert len(data) == 162
    ink = "#183245"
    gray = "#52677b"
    colors = {"base": "#295d9f", "target": "#007667", "third": "#bd4a15"}
    labels = {
        "base": "Kept original box",
        "target": "Chose destination",
        "third": "Chose third box",
    }
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 6.6), sharey=True)
    fig.subplots_adjust(left=0.071, right=0.981, top=0.712, bottom=0.22, wspace=0.12)
    fig.text(
        0.035,
        0.927,
        "QWEN 2.5–14B     /     BLOCK 20",
        color=colors["target"],
        weight="bold",
        fontsize=11,
    )
    fig.text(
        0.035,
        0.843,
        "Did the destination gain ground after removing the 32-verb signal?",
        fontsize=19,
        weight="bold",
        color=ink,
    )
    fig.text(
        0.035,
        0.776,
        "Each line connects one story’s scores before and after the edit. Above zero, the destination outranks the original box.",
        fontsize=11.5,
        color=gray,
    )
    for ax, (lang, name) in zip(
        axes, [("en", "English"), ("fr", "French"), ("zh", "Mandarin")], strict=True
    ):
        x = data[data.language == lang].sort_values("before")
        ix = np.arange(len(x))
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=gray, labelsize=10)
        ax.set_axisbelow(True)
        ax.set_xlim(-2, len(x) + 1)
        ax.set_ylim(-36, 27)
        ax.set_yticks([-30, -20, -10, 0, 10, 20])
        ax.set_xticks([])
        ax.set_title(
            f"{name}    {sum(x.choice == 'target')}/{len(x)} chose destination",
            loc="left",
            weight="bold",
            fontsize=12,
            color=ink,
            pad=10,
        )
        ax.grid(axis="y", color="#dbe4ec", lw=0.8)
        ax.axhline(0, color=ink, lw=1.15)
        ax.vlines(ix, x.before, x.after, color="#afbfce", lw=1.1)
        ax.scatter(
            ix,
            x.before,
            s=16,
            facecolor="white",
            edgecolor=gray,
            lw=0.85,
            label="Before edit",
            zorder=3,
        )
        for k, c in colors.items():
            mask = x.choice.eq(k)
            ax.scatter(
                ix[mask],
                x.loc[mask, "after"],
                s=25,
                color=c,
                edgecolor="white",
                lw=0.4,
                zorder=4,
                label=labels[k],
            )
    axes[0].set_ylabel(
        "Destination minus original score (logits)", color=gray, fontsize=10, labelpad=9
    )
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        names,
        loc="lower center",
        bbox_to_anchor=(0.50, 0.105),
        ncol=4,
        frameon=False,
        labelcolor=ink,
        fontsize=10.5,
        handletextpad=0.2,
    )
    fig.text(
        0.035,
        0.045,
        "Stories are sorted by their initial score gap within each language. All 162 initially correct answers are included. The French third-box choice is shown in orange.",
        color=gray,
        fontsize=10,
    )
    fig.savefig(out / "margins.png", dpi=155)
    fig.savefig(out / "margins.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    draw(args.source, args.out)
