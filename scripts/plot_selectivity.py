"""Generate the development comparison figure from paired aggregate estimates."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


def plot(folder):
    fits = json.loads((folder / "fit-comparison.json").read_text())
    wording = json.loads((folder / "wording-gap.json").read_text())
    norms = json.loads((folder / "norms.json").read_text())
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.6))
    languages = ["en", "fr", "zh"]
    panels = [
        (
            "Joint success",
            "Original wording",
            [
                (a, label, lambda l, a=a: fits[l]["joint"][a])
                for a, label in [
                    ("first", "One control"),
                    ("protected", "Three controls"),
                ]
            ],
        ),
        (
            "Learned patch",
            "Same eligible edits in both wordings",
            [
                (t, label, lambda l, t=t: wording[l]["trained"][t]["iia"])
                for t, label in [("eval", "Original"), ("paraphrase", "Alternate")]
            ],
        ),
        (
            "Full patch",
            "Same eligible edits in both wordings",
            [
                (t, label, lambda l, t=t: wording[l]["full"][t]["iia"])
                for t, label in [("eval", "Original"), ("paraphrase", "Alternate")]
            ],
        ),
    ]
    panels.append(
        (
            "Learned patch strength",
            "All eligible alternate-wording edits",
            [
                (a, label, lambda l, a=a: norms[l][a]["target"])
                for a, label in [
                    ("trained", "Original size"),
                    ("projected_large", "Full size"),
                ]
            ],
        )
    )
    for ax, (title, subtitle, series) in zip(axes, panels, strict=True):
        ax.set_title(title, loc="left", fontweight="bold", pad=23)
        ax.text(0, 1.035, subtitle, transform=ax.transAxes, color="#40566b", fontsize=9)
        for (_, label, get), color, offset, marker in zip(
            series, ["#285578", "#be4e19"], [-0.14, 0.14], ["o", "s"], strict=True
        ):
            for i, l in enumerate(languages):
                r = get(l)
                low, high = r["ci95"]
                ax.vlines(i + offset, low, high, color=color, linewidth=2)
                ax.scatter(
                    i + offset,
                    r["rate"],
                    s=42,
                    marker=marker,
                    color=color,
                    label=label if i == 0 else None,
                    zorder=3,
                )
                ax.text(
                    i + offset,
                    low - 0.045,
                    f"{r['rate']:.0%}",
                    ha="center",
                    va="top",
                    color=color,
                    fontsize=9,
                )
        ax.set_xlim(-0.48, 2.48)
        ax.set_ylim(0, 1.06)
        ax.set_xticks(range(3), ["English", "French", "Mandarin"])
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#c6d3db")
        ax.tick_params(length=0, pad=6)
        ax.grid(axis="y", color="#d9e3e7")
        ax.set_axisbelow(True)
        ax.legend(
            frameon=False,
            bbox_to_anchor=(0.5, -0.12),
            loc="upper center",
            ncols=2,
            fontsize=9,
            handletextpad=0.2,
            columnspacing=1,
        )
    fig.subplots_adjust(left=0.06, right=0.99, wspace=0.27, top=0.81, bottom=0.25)
    fig.text(
        0.06,
        0.035,
        "Qwen2.5-14B-Instruct  •  Block 20  •  One-move development data  •  95% intervals resample reciprocal donor pairs",
        fontsize=9,
        color="#40566b",
    )
    fig.savefig(folder / "selectivity.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    plot(parser.parse_args().folder)
