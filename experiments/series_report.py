"""Audit per-world Part 2 predictions. Summarize readout curves and strict behavior."""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

SITES = ["first_predicate", "first_sentence", "story", "name", "query"]
LANGS = ["en", "fr", "zh"]
NAMES = ["English", "French", "Mandarin"]
COLORS = ["#146578", "#bd5937", "#624a91"]


def behavior(path, age):
    frame = pd.read_parquet(path / "localize.parquet")
    if len(frame) != 5760 or frame.render_id.duplicated().any():
        raise ValueError("Missing or repeated question")
    rows = []
    for (lang, q), g in frame.groupby(["language", "query"]):
        z = g.sort_values(["world_id", "last", "visible"])
        margins = z.margin.to_numpy().reshape(96, 2, 2)
        logits = np.stack(z.logits)
        if not np.all(np.abs(margins.ravel()) == np.abs(logits[:, 0] - logits[:, 1])):
            raise ValueError("Logits and margins disagree")
        strict = margins > 0
        changed = z.gold.to_numpy()[::2] != z.gold.to_numpy()[1::2]
        if not (changed == (q in ("observer", "other"))).all():
            raise ValueError("Wrong pairing")
        rows.append(
            {
                "age": age,
                "language": lang,
                "query": q,
                "correct": strict.sum(),
                "n": strict.size,
                "ties": (margins == 0).sum(),
                "top_correct": z.top_correct.sum(),
                "outside": z.outside.mean(),
                "changed_pairs": changed.sum(),
                "both": strict.all(2).sum(),
                "pairs": len(changed),
                "all_orders": strict.all((1, 2)).sum(),
            }
        )
    return pd.DataFrame(rows)


def audit(path, age):
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest["age"] != str(age) or not (path / "status.json").exists():
        raise ValueError("Wrong or incomplete stage")
    table = pd.read_csv(path / "readouts.csv")
    pred = np.load(path / "predictions.npy", allow_pickle=False)
    panel = pd.read_parquet(path / "panel.parquet")
    if len(pred) != len(table) or panel.render_id.duplicated().any():
        raise ValueError("Unpaired predictions")
    pieces = []
    for (target, scope, label), g in table.groupby(["target", "scope", "label"]):
        ref = panel[
            (panel.language == target) & ((panel.role == "A") | (scope == "both"))
        ]
        y = ref[label].astype(int).to_numpy()
        p = pred[g.index, : len(y)]
        ok = (p == y).reshape(len(g), 96, -1, 2)
        pairs = ok.all(-1)
        if (
            (p > 1).any()
            or not (ok.sum((1, 2, 3)) == g.n_correct).all()
            or not (pairs.sum((1, 2)) == g.n_both_correct).all()
        ):
            raise ValueError("Unreproducible counts")
        if label not in ("access", "belief") or scope == "both":
            continue
        if not (y[::2] != y[1::2]).all():
            raise ValueError("Expected changed role pairs")
        for idx, w in enumerate(g.itertuples()):
            if w.scope != ("A_matched" if w.site in ("name", "query") else "A"):
                continue
            pieces.append((w.Index, pairs[idx].mean(1)))
    ix, worlds = zip(*pieces, strict=True)
    view = table.loc[list(ix)].copy()
    view["age"] = age
    return view, np.stack(worlds), manifest["panels"]


def bands(table, worlds):
    # Simultaneous across the observed blocks and checkpoints per direction/site/label.
    counts = np.random.default_rng(31).multinomial(96, np.full(96, 1 / 96), size=5000)
    out = []
    for _, g in table.groupby(["source", "target", "label", "site"]):
        a = g[g.method == "activation"].copy()
        b = g[~g.method.isin(["activation", "shuffled"])]
        base = b.groupby("age").both_correct.max()
        a["surface"] = a.age.map(base)
        sample = counts @ worlds[a.index].T / 96
        obs = a.both_correct.to_numpy()
        width = np.quantile(np.max(np.abs(sample - obs), axis=1), 0.95)
        a["low"] = np.maximum(0, obs - width)
        a["high"] = np.minimum(1, obs + width)
        # Select the strongest simple surface baseline anew in each resample.
        delta = sample.copy()
        for age, surface in b.groupby("age"):
            best = (counts @ worlds[surface.index].T / 96).max(axis=1)
            delta[:, a.age.to_numpy() == age] -= best[:, None]
        observed_gap = obs - a.surface.to_numpy()
        correction = np.quantile(np.max(np.abs(delta - observed_gap), axis=1), 0.95)
        a["surface_advantage_low"] = observed_gap - correction
        a["surface_advantage_high"] = observed_gap + correction
        a["point_screen"] = (
            (a.balanced_accuracy >= 0.8)
            & (a.n_last_negative >= 72)
            & (a.n_last_positive >= 72)
        )
        for name, offset in [("relaxed", -0.05), ("nominal", 0.0), ("strict", 0.05)]:
            a[name] = (
                (a.balanced_accuracy >= 0.80 + offset)
                & (a.n_last_negative >= 96 * (0.75 + offset))
                & (a.n_last_positive >= 96 * (0.75 + offset))
                & (a.surface_advantage_low > 0)
            )
        a["shuffled"] = (
            g[g.method == "shuffled"]
            .set_index(["age", "layer"])
            .both_correct.reindex(pd.MultiIndex.from_frame(a[["age", "layer"]]))
            .to_numpy()
        )
        out.append(a)
    return pd.concat(out, ignore_index=True)


def windows(scores):
    """Report descriptive two-point runs and later reversals. No onset inference."""
    for axis, other in [("age", "layer"), ("layer", "age")]:
        group = ["source", "target", "label", "site", other]
        for values, g in scores.groupby(group):
            curve = g.sort_values(axis)
            x = curve[axis].to_numpy()
            for cutoff in ["relaxed", "nominal", "strict"]:
                passes = curve[cutoff].to_numpy()
                consecutive = np.flatnonzero(passes[:-1] & passes[1:])
                first = int(consecutive[0]) if len(consecutive) else None
                yield {
                    **dict(zip(group, values, strict=True)),
                    "axis": axis,
                    "cutoff": cutoff,
                    "n": len(curve),
                    "n_pass": int(passes.sum()),
                    "first_of_two": None if first is None else int(x[first]),
                    "later_misses": None
                    if first is None
                    else int((~passes[first + 2 :]).sum()),
                    "terminal_only": bool(passes[-1] and not passes[:-1].any()),
                }


def position_contrasts(table, worlds):
    """Fixed block, matched role A. Resample all orders of a history together."""
    d = table[(table.method == "activation") & (table.layer == 15)]
    counts = np.random.default_rng(31).multinomial(96, np.full(96, 1 / 96), size=5000)
    for (age, source, target, label), g in d.groupby(
        ["age", "source", "target", "label"]
    ):
        if len(g) != len(SITES) or set(g.site) != set(SITES):
            raise ValueError("Incomplete positions")
        lookup = dict(zip(g.site, g.index, strict=True))
        for left, right in [("story", "name"), ("name", "query"), ("story", "query")]:
            x, y = (worlds[lookup[site]] for site in [left, right])
            diff = counts @ (y - x) / 96
            low, high = np.quantile(diff, [0.025, 0.975])
            yield {
                "age": age,
                "source": source,
                "target": target,
                "label": label,
                "from": left,
                "to": right,
                "from_both": round(x.sum() * 2),
                "to_both": round(y.sum() * 2),
                "pairs": 192,
                "histories": 96,
                "delta": (y - x).mean(),
                "lo": low,
                "hi": high,
            }


def plot_positions(scores, out):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6), sharex=True, sharey=True)
    ref = scores[scores.layer == 15]
    ages = sorted(scores.age.unique())
    for col, (src, tgt, title) in enumerate(
        [
            ("en", "fr", "English → French"),
            ("fr", "en", "French → English"),
            ("en", "zh", "English → Mandarin"),
        ]
    ):
        for row, label in enumerate(["access", "belief"]):
            chart = axes[row, col]
            for i, age in enumerate(ages):
                mask = (
                    (ref.age == age)
                    & (ref.source == src)
                    & (ref.target == tgt)
                    & (ref.label == label)
                )
                values = ref[mask].set_index("site").loc[SITES, "both_correct"]
                chart.plot(
                    range(5),
                    values,
                    marker="o",
                    ms=4,
                    color=plt.cm.viridis(0.13 + 0.72 * i / max(1, len(ages) - 1)),
                    label=f"{age / 1000:g}T",
                )
            chart.axhline(0.75, lw=0.8, ls=":", color="#8d9395")
            chart.set_xticks(
                range(5),
                ["First cue", "First stop", "Story end", "Name", "Prompt end"],
                rotation=28,
                ha="right",
            )
            chart.set_ylim(-0.03, 1.05)
            chart.spines[["top", "right"]].set_visible(False)
            if row == 0:
                chart.set_title(title, fontsize=11)
            if col == 0:
                chart.set_ylabel(label.capitalize() + " paired accuracy")
    fig.suptitle("Position in the prompt at decoder output 15", fontsize=15)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=len(ages),
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0.01, 1, 0.90))
    fig.savefig(out / "positions.png", dpi=175)
    plt.close(fig)


def plot(scores, out):
    ages = sorted(scores.age.unique())
    fig, ax = plt.subplots(
        2,
        len(ages),
        figsize=(3.1 * len(ages) + 1, 5.4),
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    for j, age in enumerate(ages):
        for i, label in enumerate(["access", "belief"]):
            chart = ax[i, j]
            g = scores[
                (scores.age == age) & (scores.source == "en") & (scores.label == label)
            ]
            chart.axhline(0.75, lw=1, color="#8d9395", ls=":")
            for target, color, title in zip(LANGS, COLORS, NAMES, strict=True):
                for site, style in [("story", "-"), ("query", "--")]:
                    a = g[(g.target == target) & (g.site == site)].sort_values("layer")
                    chart.plot(
                        a.layer,
                        a.both_correct,
                        color=color,
                        ls=style,
                        lw=1.6,
                        label=title if site == "story" else None,
                    )
            chart.spines[["top", "right"]].set_visible(False)
            chart.set_xticks([0, 7, 15, 23, 31])
            chart.set_yticks([0, 0.25, 0.5, 0.75, 1])
            chart.set_ylim(-0.03, 1.04)
            if j == 0:
                chart.set_ylabel(("Access" if i == 0 else "Belief") + "\nBoth correct")
            if i == 0:
                chart.set_title(f"{age / 1000:g}T tokens", fontsize=11)
            else:
                chart.set_xlabel("Decoder block")
    fig.suptitle(
        "English readout on the first witness across pretraining", fontsize=15, y=0.99
    )
    fig.legend(
        *ax[0, 0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=3,
        frameon=False,
    )
    fig.text(
        0.5,
        0.015,
        "Solid lines show story end. Dashed lines show question end. Each point covers 192 changed pairs from 96 histories.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.89))
    fig.savefig(out / "depth-training.png", dpi=175)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("ages", type=int, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    panels, tables, arrays, beh, pooled = [], [], [], [], []
    for age in sorted(set(args.ages)):
        path = Path(f"runs/series-{age}")
        view, worlds, hashes = audit(path, age)
        panels.append(hashes)
        tables.append(view)
        arrays.append(worlds)
        beh.append(behavior(path, age))
        all_rows = pd.read_csv(path / "readouts.csv")
        pooled.append(all_rows[all_rows.scope == "both"].assign(age=age))
    if any(p != panels[0] for p in panels):
        raise ValueError("Panels differ across checkpoints")
    full = pd.concat(tables, ignore_index=True)
    worlds = np.concatenate(arrays)
    scores = bands(full, worlds)
    pd.DataFrame(position_contrasts(full, worlds)).to_csv(
        args.out / "position-changes.csv", index=False
    )
    pd.DataFrame(windows(scores)).to_csv(args.out / "readout-windows.csv", index=False)
    plot_positions(scores, args.out)
    scores.to_csv(args.out / "curves.csv", index=False, float_format="%.6f")
    scores[scores.layer == 15].to_csv(
        args.out / "block15.csv", index=False, float_format="%.6f"
    )
    pd.concat(beh).to_csv(args.out / "behavior.csv", index=False)
    pd.concat(pooled).to_csv(args.out / "pooled.csv", index=False, float_format="%.6f")
    plot(scores, args.out)


if __name__ == "__main__":
    main()
