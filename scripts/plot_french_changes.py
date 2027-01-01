"""Show all original French control changes and matched single-factor variants."""

import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

COLUMNS = [
    ("archive", "Dec 31\noriginal"),
    ("baseline", "Jan 1\nreplay"),
    ("moved", "Rename\nmoved item"),
    ("stationary", "Rename\nstill item"),
    ("observer", "Rename\nobserver"),
    ("shared", "Switch box\noccupancy"),
]
COLORS = {"Lost": "#ffcfad", "Fixed": "#92dfcc", "Same": "#e9edf3", "Other": "#decefa"}


def classify(row):
    if row.clean == row.fr:
        return "Same"
    if row.clean == row.control_gold:
        return "Lost"
    if row.fr == row.control_gold:
        return "Fixed"
    return "Other"


def table(single, original):
    old = original.copy()
    old["parent"] = old.world_id.str[-3:].astype(int)
    old["control_gold"] = old.gold
    old["donor_disagree"] = False
    old["tie_free"] = True
    old["factor"] = "archive"
    keys = ["parent", "visible"]
    selected = single.merge(old[keys], on=keys, validate="many_to_one")
    full = pd.concat([old, selected], ignore_index=True)
    if len(full) != 90 or full.duplicated([*keys, "factor"]).any():
        raise ValueError("Missing or repeated archived comparison")
    return full.set_index([*keys, "factor"]).sort_index()


def draw(data, out):
    fig, ax = plt.subplots(figsize=(11, 9))
    ax.set_xlim(-2.2, 6)
    ax.set_ylim(17.5, -2.8)
    ax.axis("off")

    def label(x, y, text, size=10, align="left", weight="normal", color="#172942"):
        ax.text(
            x,
            y,
            text,
            ha=align,
            va="center",
            fontsize=size,
            fontweight=weight,
            color=color,
        )

    label(
        -2.15,
        -2.4,
        "When does a visibility edit change the untouched object’s answer?",
        15,
        weight="bold",
    )
    label(
        -2.15,
        -1.7,
        "French Qwen prompts  ·  15 archived changes across 10 stories  ·  One factor varied per column",
        10,
    )
    label(-2.15, -0.55, "Story   ·   Original cue", 10, weight="bold")
    for x, (_, title) in enumerate(COLUMNS):
        label(x + 0.5, -0.55, title, 9, "center", "bold")
    for y, (idx, seen) in enumerate(data.index.droplevel("factor").unique()):
        label(-2.15, y + 0.5, f"{idx:03d}     ·   " + ("Saw" if seen else "Missed"), 10)
        for x, (factor, _) in enumerate(COLUMNS):
            row = data.loc[idx, seen, factor]
            tag = classify(row)
            ax.add_patch(
                Rectangle((x + 0.015, y + 0.035), 0.97, 0.93, color=COLORS[tag], lw=0)
            )
            label(
                x + 0.5,
                y + 0.5,
                tag
                + ("*" if row.donor_disagree else "")
                + ("†" if not row.tie_free else ""),
                9,
                "center",
                "bold" if tag != "Same" else "normal",
            )
    ax.axvline(1.995, ymin=0.124, ymax=0.864, color="#425370", lw=1)
    label(
        -2.15,
        15.55,
        "French donor choices    Lost = correct to wrong    Fixed = wrong to correct    Same = unchanged    Other = different error",
        9,
    )
    label(
        -2.15,
        16.18,
        "* Donor languages disagree.   † A top tie occurred in the clean answer, a donor arm or the fixed-vector control.",
        9,
    )
    label(
        -2.15,
        16.81,
        "Occupancy switches between an empty box and the untouched item’s box. Only story 069 started with an empty destination.",
        9,
    )
    fig.savefig(out, dpi=160, bbox_inches="tight", pad_inches=0.18)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("single", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    draw(
        table(
            pd.read_csv(args.single),
            pd.read_csv("reports/evidence/jan01/french-15.csv"),
        ),
        args.out,
    )
