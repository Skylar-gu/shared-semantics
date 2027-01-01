"""Plot reading, answering and editing across Apertus checkpoints from saved tables."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

DATA = Path("reports/evidence/dec31")
AGES = [210, 4200, 10172, 11852, 13952, 15000]
TICKS = ["0.21", "4.2", "10.2", "11.9", "14.0", "15"]
NAMES = {"en": "English", "fr": "French", "zh": "Mandarin"}
INK, SOFT, GRID = "#191919", "#666666", "#e7e7e7"
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"


def title(fig, head, sub, foot):
    fig.text(0.05, 0.955, head, size=16, weight="bold", color=INK, va="top")
    fig.text(0.05, 0.895, sub, size=10.5, color=SOFT, va="top")
    fig.text(0.05, 0.025, foot, size=9, color=SOFT, va="bottom", linespacing=1.5)


def abilities(out):
    """Compare one check panel of 96 histories with ordinary questions."""
    read = pd.read_csv(DATA / "simple-readouts.csv").query("split == 'check'")
    answer = pd.read_csv(DATA / "regular-behavior.csv").query("split == 'check'")
    arms = pd.read_csv(DATA / "regular-arms.csv").query(
        "split == 'check' and arm == 'swap'"
    )
    rows = []
    for lang, other in (("en", "fr"), ("fr", "en")):
        for age in AGES:
            r = read[(read.age == age) & (read.source == other) & (read.target == lang)]
            b = answer[(answer.age == age) & (answer.target == lang)]
            rows.append((lang, age, "read", int(r.both.item()), 96))
            rows.append((lang, age, "answer", int(b.paired.item()), 96))
            for source, basis, kind in (
                (lang, "local", "edit"),
                (other, "mapped", "edit_foreign"),
            ):
                a = arms[
                    (arms.age == age)
                    & (arms.source == source)
                    & (arms.target == lang)
                    & (arms.basis == basis)
                ]
                if len(a):
                    rows.append(
                        (lang, age, kind, int(a.wins.item()), int(a.eligible.item()))
                    )
    data = pd.DataFrame(rows, columns=["language", "age", "measure", "hits", "n"])
    data["percent"] = 100 * data.hits / data.n
    data.to_csv(out / "abilities.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 6.6), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.97, top=0.73, bottom=0.2, wspace=0.08)
    style = {
        "read": (
            AQUA,
            "s",
            "-",
            "Read whether the move was seen (other-language decoder)",
        ),
        "answer": (BLUE, "o", "-", "Answer both versions of a story correctly"),
        "edit": (ORANGE, "D", "-", "Change the belief, donor in the same language"),
        "edit_foreign": (
            ORANGE,
            "D",
            "none",
            "Change the belief, donor in the other language",
        ),
    }
    x = np.array(AGES) / 1000
    for ax, lang in zip(axes, ("en", "fr"), strict=True):
        for key, (color, marker, line, label) in style.items():
            g = data[(data.language == lang) & (data.measure == key)]
            ax.plot(
                g.age / 1000,
                g.percent,
                linestyle=line,
                color=color,
                lw=2,
                marker=marker,
                ms=8,
                mec="white" if key != "edit_foreign" else color,
                mew=1.5,
                mfc="white" if key == "edit_foreign" else color,
                label=label,
                zorder=3,
            )
        g = data[(data.language == lang) & (data.measure == "answer")]
        for a, p in zip(g.age / 1000, g.percent, strict=True):
            below = p > 75 or a > 11
            ax.annotate(
                f"{p:.0f}",
                (a, p),
                (0, -17 if below else 10),
                textcoords="offset points",
                ha="center",
                size=9,
                color=INK,
            )
        first = data[(data.language == lang) & (data.measure == "edit")].age.min()
        cut = x[AGES.index(first) - 1] + (first / 1000 - x[AGES.index(first) - 1]) / 2
        ax.axvspan(-0.6, cut, color="#f4f4f4", zorder=0)
        ax.text(
            cut - 0.2,
            6,
            "Grey: edits not\nscored, an earlier\ncheck failed",
            ha="right",
            size=9,
            color=SOFT,
        )
        ax.axhline(75, color=SOFT, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.set_title(NAMES[lang], loc="left", size=12, weight="bold", color=INK)
        ax.set_xlim(-0.6, 15.6)
        ax.set_ylim(0, 106)
        ax.set_xticks(x, TICKS)
        ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"])
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.tick_params(colors=SOFT, length=0, labelsize=9.5)
        ax.spines[:].set_visible(False)
        ax.set_xlabel("Training tokens (trillions)", color=SOFT, size=10)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="upper left",
        ncol=2,
        bbox_to_anchor=(0.042, 0.865),
        frameon=False,
        fontsize=9.5,
        labelcolor=INK,
    )
    title(
        fig,
        "The cue can be read long before the model answers reliably",
        "Apertus 8B, one witness, one move, 96 separate story pairs per language at six training checkpoints",
        "Dashed line: the 75% bar for answers. Numbers label the answer line. Edits count only cases the model first got right; a missing diamond was not tested.\n"
        "Only 11.9T passed every first check for edits between languages. One phrase gives the cue away, so this does not show belief tracking.",
    )
    fig.savefig(out / "abilities.png", dpi=170)
    plt.close(fig)


def layers(out):
    """Map paired access accuracy at story end over layer and training."""
    d = pd.read_csv(DATA / "curves.csv").query(
        "site == 'story' and scope == 'A' and label == 'access' and method == 'activation'"
    )
    panels = [("en", "en"), ("fr", "fr"), ("zh", "zh"), ("en", "fr"), ("en", "zh")]
    if (
        d.duplicated(["source", "target", "age", "layer"]).any()
        or not (d.n_pairs == 192).all()
    ):
        raise ValueError("Unexpected readout rows")
    cmap = LinearSegmentedColormap.from_list(
        "blue", ["#f3f8fe", "#cce3fd", "#84b9f3", "#338ced", "#1757ac", "#0e3d7e"]
    )
    fig, axes = plt.subplots(1, 5, figsize=(13, 7.4), sharey=True)
    fig.subplots_adjust(left=0.06, right=0.9, top=0.72, bottom=0.2, wspace=0.12)
    for i, (ax, (source, target)) in enumerate(zip(axes, panels, strict=True)):
        z = d[(d.source == source) & (d.target == target)].pivot(
            index="layer", columns="age", values="both_correct"
        )[AGES]
        image = ax.imshow(
            100 * z, cmap=cmap, vmin=0, vmax=100, aspect="auto", origin="lower"
        )
        ax.set_xticks(range(6), TICKS, rotation=45)
        ax.set_yticks([0, 7, 15, 23, 31])
        ax.set_xticks(np.arange(-0.5, 6), minor=True)
        ax.grid(which="minor", axis="x", color="white", lw=2)
        ax.tick_params(which="both", colors=SOFT, length=0, labelsize=9.5)
        ax.spines[:].set_visible(False)
        ax.set_title(NAMES[target], loc="left", size=11.5, weight="bold", color=INK)
        peak = z.max()
        print(
            source,
            target,
            {a: (int(z[a].idxmax()), round(100 * peak[a])) for a in AGES},
        )
    axes[0].set_ylabel("Layer (0 is first)", color=SOFT, size=10)
    fig.text(
        0.5 * (0.06 + 0.9),
        0.115,
        "Training tokens (trillions)",
        color=SOFT,
        size=10,
        ha="center",
    )
    left, mid = axes[0].get_position(), axes[2].get_position()
    r0, r1 = axes[3].get_position(), axes[4].get_position()
    for a, b, text in (
        (left.x0, mid.x1, "Decoder trained in the same language"),
        (r0.x0, r1.x1, "Decoder trained in English"),
    ):
        fig.add_artist(plt.Line2D([a, b], [0.775, 0.775], color="#c2c2c2", lw=1))
        fig.text(a, 0.785, text, size=11, color=INK)
    cax = fig.add_axes((0.925, 0.3, 0.013, 0.34))
    bar = fig.colorbar(image, cax=cax, ticks=[0, 50, 100])
    bar.ax.set_yticklabels(["0%", "50%", "100%"], color=SOFT, size=9.5)
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=0)
    title(
        fig,
        "Who saw the move is readable in every language, and the English reading transfers unevenly",
        "Apertus 8B, two witnesses. Share of 192 story pairs where a decoder at the end of the story got both versions right",
        "The two versions swap the witnesses' names, so wording alone does not give the answer. Low transfer can also mean a shifted\n"
        "cut-off instead of a missing signal. A readable signal is not proof that the model uses it.",
    )
    fig.savefig(out / "layers.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("results/training-figures"))
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    plt.rcParams["font.family"] = "DejaVu Sans"
    abilities(out)
    layers(out)
