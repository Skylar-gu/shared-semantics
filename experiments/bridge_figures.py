"""Post hoc handoff strata and original two-box developmental comparison."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

INK = "#142943"
GREEN = "#00786A"
RUST = "#B54320"
BLUE = "#3165A5"


def style(ax):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, colors=INK, pad=6)
    ax.grid(axis="y", color="#E3E9F0", linewidth=0.9)


def handoffs(folder, archive, out):
    d = {
        r["i"]: r
        for r in json.loads((archive / "pilot2.json").read_text())
        if r["k"] == 2 and r["vis"]
    }
    values = []
    for path in sorted(folder.glob("batch*.json")):
        for r in json.loads(path.read_text()):
            if r["role"] != "observer" or not r["handoff"]:
                continue
            w = d[r["world_id"]]
            first, second = w["mv"]
            assert first[0] != second[0] and r["gold"] == (
                second[1] if r["visible"] else first[1]
            )
            values.append(
                {
                    "lang": r["lang"],
                    "shots": r["shots"],
                    "repeat": r["repeat"],
                    "returned": w["init"] == second[1],
                    "first_seen": first[2],
                    "world": r["world_id"],
                    "correct": r["pred"] == r["gold"],
                }
            )
    keys = ["lang", "shots", "repeat", "returned", "first_seen"]
    g = pd.DataFrame(values).groupby([*keys, "world"]).correct
    assert g.size().eq(2).all() and g.ngroups == 990
    groups = g.all().groupby(level=keys).agg(["sum", "size"]).reset_index()
    groups.to_csv(out / "handoff-strata.csv", index=False)
    scores = pd.read_csv(folder / "scores.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.6))
    fig.subplots_adjust(left=0.07, right=0.97, top=0.75, bottom=0.22, wspace=0.24)
    fig.text(
        0.05,
        0.91,
        "Worked examples helped on English handoffs",
        color=INK,
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.05,
        0.83,
        "Both answers correct for 55 stories where the observer made the first move",
        color=INK,
        fontsize=11,
    )
    for ax in axes:
        style(ax)
    left, right = axes
    x = np.arange(3)
    for rep, label, color in [(0, "Question once", GREEN), (1, "Question twice", BLUE)]:
        counts = (
            scores.query("lang=='en' and repeat==@rep").sort_values("shots").handoff
        )
        bars = left.bar(
            x + (rep - 0.5) * 0.37, counts, width=0.34, color=color, label=label
        )
        left.bar_label(bars, padding=3, color=INK)
    left.set(
        ylim=(0, 55),
        xticks=x,
        xticklabels=["0", "2", "4"],
        xlabel="Worked examples",
        ylabel="Correct pairs out of 55",
    )
    left.legend(frameon=False, loc="upper left", fontsize=9)
    sub = (
        groups.query("lang=='en' and repeat==0 and shots==4")
        .groupby("first_seen")
        .sum()
    )
    assert sub["size"].sum() == 55
    bars = right.bar(
        [0, 1], 100 * sub["sum"] / sub["size"], width=0.52, color=[RUST, GREEN]
    )
    right.bar_label(
        bars,
        labels=[
            f"{int(a)}/{int(b)}" for a, b in zip(sub["sum"], sub["size"], strict=True)
        ],
        padding=3,
        color=INK,
    )
    right.set(
        ylim=(0, 120),
        yticks=[0, 25, 50, 75, 100],
        yticklabels=["0%", "25%", "50%", "75%", "100%"],
        xticks=[0, 1],
        xticklabels=["Missed", "Saw"],
        xlabel="Did the second mover see the first move?",
    )
    right.text(
        0.01,
        0.95,
        "Four examples, one question",
        transform=right.transAxes,
        fontsize=10,
        color=INK,
    )
    fig.text(
        0.05,
        0.03,
        "Right panel groups the same 55 histories after scoring. The groups also differ in return paths.",
        fontsize=9,
        color=INK,
    )
    fig.savefig(out / "handoffs.png", dpi=160)


def boxes(folder, out):
    data = pd.read_csv(folder / "box.csv")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    fig.subplots_adjust(left=0.09, right=0.96, top=0.74, bottom=0.2)
    style(ax)
    fig.text(
        0.06,
        0.91,
        "When did Apertus answer both stories correctly?",
        color=INK,
        fontsize=16,
        weight="bold",
    )
    fig.text(
        0.06,
        0.83,
        "Original English two-box task  ·  96 changed pairs at each training checkpoint",
        color=INK,
        fontsize=11,
    )
    for form, label, color in [
        ("explicit", "Regular prompt", GREEN),
        ("two", "Two examples", BLUE),
    ]:
        s = data.query(
            "language=='en' and form==@form and query=='observer'"
        ).sort_values("age")
        x = s.age.to_numpy() / 1000
        ax.plot(x, s.both, "o-", label=label, color=color, linewidth=2, markersize=7)
        if form == "explicit":
            ax.vlines(x, 96 * s.lo, 96 * s.hi, linewidth=1.5, color=color)
    ax.axhline(72, linestyle="--", color=RUST, label="72-pair threshold", linewidth=1)
    ax.set(
        xlabel="Pretraining tokens (trillions)",
        ylabel="Correct pairs out of 96",
        ylim=(-3, 103),
        yticks=[0, 24, 48, 72, 96],
        xticks=x,
        xticklabels=[f"{v:g}" for v in x],
    )
    ax.legend(loc="lower right", frameon=False)
    fig.text(
        0.06,
        0.035,
        "Bars show pointwise 95% history bootstrap intervals for the regular prompt. Lines connect sampled checkpoints.",
        color=INK,
        fontsize=9,
    )
    fig.savefig(out / "boxes.png", dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--boxes", type=Path)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.archive:
        handoffs(Path("runs/handoff-icl-v1"), args.archive, args.out)
    if args.boxes:
        boxes(args.boxes, args.out)
