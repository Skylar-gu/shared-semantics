"""Replot the independently recounted six-checkpoint Apertus panel."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import FixedLocator

INK = "#142e43"
MUTED = "#50677a"
TEAL = "#007a73"
ORANGE = "#bc501a"
BLUE = "#3159b0"
GRID = "#dce4ec"
AGES = np.array([210, 4200, 10172, 11852, 13952, 15000])
X = AGES / 1000
LANGS = {"en": "English", "fr": "French", "zh": "Mandarin"}
ROOT = Path("reports/evidence/bridge")
OUT = Path("reports/evidence/development")
plt.rcParams.update(
    {
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "font.size": 11,
        "pdf.fonttype": 42,
    }
)


def panel(df, lang, form):
    sub = df.query("language==@lang and form==@form and query=='observer'").sort_values(
        "age"
    )
    assert np.array_equal(sub.age, AGES) and (sub.changed == 96).all()
    return sub


def page(title, subtitle):
    fig, axes = plt.subplots(1, 3, figsize=(14, 6.45))
    fig.subplots_adjust(left=0.057, right=0.982, top=0.712, bottom=0.266, wspace=0.18)
    fig.text(
        0.038,
        0.925,
        "APERTUS  8B     /     SIX TRAINING CHECKPOINTS",
        color=TEAL,
        weight="bold",
        fontsize=11,
    )
    fig.text(0.038, 0.842, title, fontsize=21, weight="bold")
    fig.text(0.038, 0.782, subtitle, color=MUTED, fontsize=12)
    for ax, lang in zip(axes, LANGS.values(), strict=True):
        ax.set_title(lang, loc="left", weight="bold", fontsize=14, pad=11)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.set_xlim(-0.35, 15.56)
        ax.set_xticks(
            X, ["0.21", "4.2", "10.17", "11.85", "13.95", "15"], rotation=49, ha="right"
        )
        ax.tick_params(length=0, pad=5, labelsize=10)
        ax.grid(axis="y", color=GRID, linewidth=0.9)
    fig.text(
        0.52,
        0.136,
        "Pretraining tokens (trillions)",
        ha="center",
        color=MUTED,
        fontsize=11,
    )
    return fig, axes


def export(fig, pdf, name, note):
    fig.text(0.038, 0.055, note, color=MUTED, fontsize=10.5, linespacing=1.5)
    pdf.savefig(fig)
    fig.savefig(OUT / (name + ".png"), dpi=165)
    plt.close(fig)


def pairs(df, pdf):
    fig, axes = page(
        "English reached 96 out of 96, then lost 25 pairs",
        "Both versions of a story had to be right. The dashed line marks 72 of 96 changed pairs on the ordinary prompt.",
    )
    for ax, lang in zip(axes, LANGS, strict=True):
        s = panel(df, lang, "explicit")
        ax.set(ylim=(-6, 109), yticks=[0, 24, 48, 72, 96])
        ax.axhline(72, ls=(0, (4, 4)), color=ORANGE, lw=1.5)
        ax.vlines(X, s.lo * 96, s.hi * 96, color=TEAL, lw=2, alpha=0.55)
        ax.plot(X, s.both, "o-", color=TEAL, mec="white", lw=2.2, ms=8)
        for i, (x, y) in enumerate(zip(X, s.both, strict=True)):
            dy = 12 if y >= 90 or i == 0 or (lang == "zh" and i == 3) else -21
            if lang == "zh" and i == 5:
                dy = -20
            if lang == "fr" and i in (2, 4, 5):
                dy = -29
            ax.annotate(
                str(y),
                (x, y),
                xytext=(0, dy),
                textcoords="offset points",
                ha="center",
                weight="bold",
                fontsize=10,
            )
    export(
        fig,
        pdf,
        "pairs",
        "Vertical bars show 95% bootstrap intervals over 96 histories. Lines connect sampled checkpoints.\nThe full screen also checks individual observer and physical answers. Mandarin fell short on physical answers at all six ages.",
    )


def availability(df, pdf):
    fig, axes = page(
        "Who saw the move was readable from the first checkpoint",
        "Correct answers out of 192 individual stories. The classifier reads visibility from block 15. Apertus answers the belief question.",
    )
    for ax, lang in zip(axes, LANGS, strict=True):
        s = panel(df, lang, "explicit")
        assert (s.visible == 192).all()
        ax.set(ylim=(0, 211), yticks=[0, 48, 96, 144, 192])
        ax.plot(X, s.visible, "s--", color=BLUE, ms=7, lw=2, mec="white")
        ax.plot(X, s.correct, "o-", color=TEAL, ms=8, lw=2.2, mec="white")
        ax.annotate(
            "Visibility classifier  192/192",
            (5.4, 192),
            xytext=(0, 8),
            ha="center",
            textcoords="offset points",
            fontsize=10,
            color=BLUE,
            weight="bold",
        )
        for i, (x, y) in enumerate(zip(X, s.correct, strict=True)):
            ax.annotate(
                str(y),
                (x, y),
                xytext=((-4 if i == 4 else 3 if i == 5 else 0), -19 if i != 4 else -27),
                textcoords="offset points",
                ha="center",
                color=TEAL,
                weight="bold",
                fontsize=10,
            )
        ax.text(
            0.05,
            0.21,
            "Model belief answers",
            transform=ax.transAxes,
            color=TEAL,
            weight="bold",
            fontsize=10,
        )
    export(
        fig,
        pdf,
        "availability",
        "At each age the classifier was fitted on separate English histories and tested in all three languages. The two tasks ask different questions.\nA classifier could use wording alone. These scores cannot tell us whether the model used that signal to answer.",
    )


def prompting(df, pdf):
    fig, axes = page(
        "Two examples helped early and hurt later in English",
        "Change in correct observer pairs when two examples precede the question. Each dot compares the same 96 changed histories.",
    )
    for ax, lang in zip(axes, LANGS, strict=True):
        a, b = [panel(df, lang, form).both.to_numpy() for form in ("explicit", "two")]
        diff = b - a
        ax.set(ylim=(-61, 74), yticks=[-50, -25, 0, 25, 50])
        ax.yaxis.set_major_locator(FixedLocator([-50, -25, 0, 25, 50]))
        ax.axhline(0, color=MUTED, lw=1.2)
        for x, y in zip(X, diff, strict=True):
            c = TEAL if y > 0 else ORANGE if y < 0 else MUTED
            ax.vlines(x, 0, y, color=c, lw=3)
            ax.scatter(x, y, color=c, s=62, zorder=3)
            ax.annotate(
                f"{y:+d}" if y else "0",
                (x, y),
                xytext=(0, 9 if y >= 0 else -17),
                textcoords="offset points",
                ha="center",
                color=c,
                weight="bold",
                fontsize=10,
            )
    export(
        fig,
        pdf,
        "examples",
        "Positive values mean the examples helped. At 4.2T, English rose from 66 to 96 correct pairs. At 15T, it fell from 94 to 49.\nThe same demonstrations were used throughout. These counts describe the observer question only.",
    )


def main():
    df = pd.read_csv(ROOT / "box.csv")
    OUT.mkdir(exist_ok=True, parents=True)
    with PdfPages(OUT / "apertus.pdf") as pdf:
        for draw in (pairs, availability, prompting):
            draw(df, pdf)


if __name__ == "__main__":
    main()
