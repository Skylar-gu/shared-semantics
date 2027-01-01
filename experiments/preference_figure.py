"""Plot the main study and projected preference control on separate scales."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("reports/evidence/preference")
INK = "#142e43"
GREY = "#53697c"
TEAL = "#007a73"
ORANGE = "#bc501a"
BLUE = "#3159b0"


def main():
    df = pd.read_csv(OUT / "causal.csv").set_index(["language", "arm"])
    geometry = pd.read_csv(OUT / "geometry.csv").set_index(["language", "space"])
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(13, 6), gridspec_kw={"width_ratios": [1, 1.35]}
    )
    fig.subplots_adjust(left=0.11, right=0.965, top=0.68, bottom=0.24, wspace=0.27)
    fig.text(
        0.04,
        0.92,
        "QWEN  2.5–14B     /     BLOCK 20",
        color=TEAL,
        weight="bold",
        fontsize=11,
    )
    fig.text(
        0.04,
        0.83,
        "Can a change in liking stand in for a change in seeing?",
        color=INK,
        fontsize=20,
        weight="bold",
    )
    fig.text(
        0.04,
        0.765,
        "The two shifts have similar lengths. Only a small part of the preference shift points along the seeing shift.",
        color=GREY,
        fontsize=12,
    )
    for ax, title in [
        (a, "Cosine between the two shifts"),
        (b, "Belief answers flipped to the intended location"),
    ]:
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, colors=GREY, labelsize=11, pad=7)
        ax.set_title(title, loc="left", weight="bold", color=INK, fontsize=12, pad=20)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dce4ec")
        ax.set_ylim(-0.48, 2.52)
        ax.set_xticks(np.arange(0, 1.01, 0.25))
    a.set_xlim(-0.02, 1.13)
    b.set_xlim(-0.02, 1.15)
    a.set_yticks([2, 1, 0], ["English", "French", "Mandarin"])
    b.set_yticks([])
    b.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
    for j, l in enumerate(("en", "fr", "zh")):
        y = 2 - j
        for i, (k, c, title) in enumerate(
            [("fit_full", TEAL, "Full vectors"), ("fit_four", BLUE, "Four coordinates")]
        ):
            x = geometry.loc[(l, k), "cosine"]
            yy = y + 0.12 - i * 0.24
            a.hlines(yy, 0, x, color=c, lw=3)
            a.scatter(x, yy, color=c, s=62, zorder=3, label=title if not j else None)
            a.text(x + 0.04, yy, f"{x:.2f}", color=c, va="center", weight="bold")
        for i, (k, c, title) in enumerate(
            [
                ("seeing", TEAL, "Seeing"),
                ("matched", ORANGE, "Preference"),
                ("random", GREY, "Random"),
            ]
        ):
            r = df.loc[(l, k)]
            yy = y + 0.235 - i * 0.235
            x = r.strict / r.eligible
            b.hlines(yy, r.lo, r.hi, color=c, lw=2)
            b.scatter(x, yy, color=c, s=62, zorder=3, label=title if not j else None)
            b.text(
                r.hi + 0.025,
                yy,
                f"{int(r.strict)}/{int(r.eligible)}",
                color=c,
                va="center",
                weight="bold",
            )
    for ax in (a, b):
        ax.legend(
            loc="upper left",
            bbox_to_anchor=(-0.05, -0.10),
            ncol=3,
            frameon=False,
            handletextpad=0.1,
            columnspacing=1.1,
            labelcolor=INK,
            fontsize=10,
        )
    fig.text(
        0.04,
        0.045,
        "Four coordinates selected for seeing can make the shifts look more alike.  All three edits use full vectors of equal length.\nOnly initially correct answers are eligible. Bars show 95% intervals from 5,000 resamples of 28 linked history pairs.",
        fontsize=10,
        color=GREY,
        linespacing=1.4,
    )
    fig.savefig(OUT / "preference.png", dpi=165)
    fig.savefig(OUT / "preference.pdf")


if __name__ == "__main__":
    main()
