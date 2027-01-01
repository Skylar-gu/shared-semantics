"""Cross-check probe predictions, externally compose two bits, compare checkpoints."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.kernel_ridge import KernelRidge
from threadpoolctl import threadpool_limits

from experiments.proposal_probes import load, validate
from shared_computation.cli import digest
from shared_computation.probes import kernel


def composed(physical, visible):
    return np.where(visible, physical, 1 - physical)


def decode(run):
    meta = json.loads((run / "manifest.json").read_text())
    if digest(meta) != json.loads((run / "status.json").read_text())["manifest"]:
        raise ValueError("Manifest mismatch")
    table, x, layers = load(run)
    validate(table)
    prior = pd.read_parquet(run / "probe_metrics.parquet")
    prior = prior[prior.method == "activation"].set_index(
        ["target", "template", "layer", "label"]
    )
    train = (
        table[table.split == "fit"]
        .sort_values(["world_id", "visible"])
        .index.to_numpy()
    )
    labels = ["physical", "visible", "observer"]
    y = table[labels].to_numpy(dtype=int)
    dev = table[table.split == "dev"]
    targets = np.hstack([np.eye(2)[y[train, j]] for j in range(3)])
    entries = []
    for i, layer in enumerate(layers):
        gram = kernel(x[:, i].double().numpy(), train)
        reg = KernelRidge(kernel="precomputed", alpha=0.1).fit(gram[train], targets)
        pred = reg.predict(gram).reshape(len(y), 3, 2).argmax(axis=2)
        for (lang, template), g in dev.groupby(["language", "template"]):
            g = g.sort_values(["world_id", "visible"])
            idx = g.index.to_numpy()
            ok = pred[idx] == y[idx]
            for j, label in enumerate(labels):
                ref = prior.loc[(lang, template, layer, label)]
                if (
                    not np.isclose(ok[:, j].mean(), ref.balanced_accuracy)
                    or ok[:, j].reshape(-1, 2).all(1).sum() != ref.n_both_correct
                ):
                    raise ValueError("Linear refit mismatch")
            external = composed(pred[idx, 0], pred[idx, 1])
            for j, r in enumerate(g.itertuples()):
                entries.append(
                    {
                        "checkpoint": meta["checkpoint"],
                        "language": lang,
                        "template": template,
                        "layer": layer,
                        "world_id": r.world_id,
                        "visible": r.visible,
                        "access": ok[j, 1],
                        "physical": ok[j, 0],
                        "belief": ok[j, 2],
                        "composed": bool(external[j] == r.observer),
                    }
                )
    return pd.DataFrame(entries)


def effect(a, b):
    if not a.index.equals(b.index) or not a.index.is_unique:
        raise ValueError("Missing or repeated worlds")
    delta = a.astype(float) - b.astype(float)
    means = np.random.default_rng(30).choice(delta, (5000, len(delta))).mean(1)
    return {
        "n": len(delta),
        "difference": delta.mean(),
        "lo": np.quantile(means, 0.025),
        "hi": np.quantile(means, 0.975),
    }


def summarize(data):
    flags = ["access", "physical", "belief", "composed"]
    keys = ["checkpoint", "language", "template", "layer"]
    group = data.groupby([*keys, "world_id"])
    if not group.size().eq(2).all() or not group.visible.nunique().eq(2).all():
        raise ValueError("Unpaired cases")
    correct = group[flags].mean().reset_index()
    pair = group[flags].all().reset_index()
    result = (
        correct.groupby(keys)[flags]
        .mean()
        .join(pair.groupby(keys)[flags].sum().add_suffix("_pairs"))
        .reset_index()
    )
    entries = []
    for (lang, template), g in correct[correct.layer == 15].groupby(
        ["language", "template"]
    ):

        def panel(key, frame=g):
            return frame[frame.checkpoint == key].set_index("world_id").sort_index()

        early = panel("early")
        final = panel("apertus")
        for label in flags:
            entries.append(
                {
                    "language": lang,
                    "template": template,
                    "contrast": "late-minus-early",
                    "label": label,
                    **effect(final[label], early[label]),
                }
            )
        for name, part in [("early", early), ("apertus", final)]:
            entries.append(
                {
                    "language": lang,
                    "template": template,
                    "contrast": "composed-minus-direct",
                    "label": name,
                    **effect(part.composed, part.belief),
                }
            )
    return result, pd.DataFrame(entries)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("runs"))
    parser.add_argument(
        "--out", type=Path, default=Path("reports/evidence/development")
    )
    parser.add_argument("--bloom", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    names = ["early", "apertus"] + (["bloom"] if args.bloom else [])
    frames = []
    answers = []
    for key in names:
        folder = args.root / ("proposal-" + key)
        frame = decode(folder)
        frames.append(frame)
        table = pd.read_csv(folder / "behavior.csv")
        table["checkpoint"] = key
        answers.append(table)
    combined = pd.concat(frames, ignore_index=True)
    combined.to_parquet(args.out / "decoder-predictions.parquet", index=False)
    summary, effects = summarize(combined)
    summary.to_csv(args.out / "readout.csv", index=False)
    effects.to_csv(args.out / "effects.csv", index=False)
    pd.concat(answers, ignore_index=True).to_csv(args.out / "behavior.csv", index=False)


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
