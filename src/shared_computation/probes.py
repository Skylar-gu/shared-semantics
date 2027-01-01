"""Descriptive one-move probes. All fits use explicit pilot worlds 0–63 only."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.kernel_ridge import KernelRidge
from sklearn.utils.class_weight import compute_sample_weight
from threadpoolctl import threadpool_limits

from .das import require_fit

LABELS = ("visible", "role", "object", "physical", "observer")
LANGUAGES = ("en", "fr", "zh")


def load_pilot(path):
    worlds = json.loads((path / "worlds.json").read_text())
    seed = worlds[0]["seed"]
    ids = [f"pilot-{seed}-1-{i:04d}" for i in range(96)]
    if [w["world_id"] for w in worlds] != ids or any(
        w["split"] != "pilot" for w in worlds
    ):
        raise ValueError("Only the ordered one-move pilot manifest is allowed")
    table = pd.read_csv(path / "behavior.csv")
    table = table[table["query"] == "observer"].copy()
    table["visible"] = table.visible.astype(int)
    index = ["language", "template", "world_id", "visible"]
    table = table.sort_values(index).reset_index(drop=True)
    expected = pd.MultiIndex.from_product(
        [LANGUAGES, ["explicit", "paraphrase"], ids, [0, 1]]
    )
    if not pd.MultiIndex.from_frame(table[index]).equals(expected):
        raise ValueError("Incomplete observer pairs, duplicates or unknown worlds")
    answers = {
        (w["world_id"], int(v)): t["answers"]
        for w in worlds
        for v, t in w["variants"].items()
    }
    for key in LABELS[1:]:
        table[key] = [answers[w, v][key] for w, v in zip(table.world_id, table.visible)]
    table["fit"] = table.world_id.isin(ids[:64])
    require_fit(table.loc[table.fit, "world_id"], ids[:64])
    vectors = {}
    geometry = None
    for infile in sorted((path / "features").glob("*.pt")):
        shard = torch.load(infile, map_location="cpu", weights_only=True)
        layout = (list(shard["layers"]), list(shard["sites"]))
        if geometry is None:
            geometry = layout
        if geometry != layout or shard["features"].shape[1:3] != tuple(
            map(len, layout)
        ):
            raise ValueError("Inconsistent feature layout")
        for key, tensor in zip(shard["ids"], shard["features"], strict=True):
            if key in vectors:
                raise ValueError("Duplicate cache record")
            vectors[key] = tensor
    if not table.render_id.is_unique or set(vectors) != set(table.render_id):
        raise ValueError("Feature IDs do not match observer prompts")
    return table, torch.stack([vectors[k] for k in table.render_id]), *geometry


def scores(y, pred):
    """Rows ordered by (world, visibility), so a pair requires both correct."""
    ok = pred == y
    return {
        "balanced_accuracy": np.mean([ok[y == c].mean() for c in np.unique(y)]),
        "accuracy": ok.mean(),
        "both_correct": ok.reshape(-1, 2).all(1).mean(),
        "n": len(y),
        "n_worlds": len(y) // 2,
    }


def kernel(x, train):
    """Linear kernel with centering and global RMS norm fitted on source only."""
    z = x - x[train].mean(axis=0)
    scale = np.mean(np.sum(z[train] ** 2, axis=1))
    return (z @ z[train].T) / max(scale, 1e-12)


def evaluate(table, features, layers, sites, seed=30):
    """Class-balanced linear ridge in dual form for the small pilot sample."""
    rng = np.random.default_rng(seed)
    records = []
    ys = {k: table[k].to_numpy() for k in LABELS}
    dev = {
        (lang, template): group.index.to_numpy()
        for (lang, template), group in table[~table.fit].groupby(
            ["language", "template"]
        )
    }

    def fit_source(source):
        train = table.index[
            table.fit & (table.language == source) & (table.template == "explicit")
        ].to_numpy()

        def log(pred, label, method, site="none", layer=-1):
            for (target, template), test in dev.items():
                records.append(
                    dict(
                        source=source,
                        target=target,
                        template=template,
                        label=label,
                        method=method,
                        site=site,
                        layer=layer,
                        seed=seed,
                        n_fit=len(train),
                        **scores(ys[label][test], pred[test]),
                    )
                )

        permutation = rng.permutation(len(train))

        def probe(x, method, site="none", layer=-1):
            gram = kernel(x, train)
            for label, y in ys.items():
                classes = np.unique(y[train])
                for shuffle in [False, True] if method == "activation" else [False]:
                    truth = y[train[permutation]] if shuffle else y[train]
                    weights = compute_sample_weight("balanced", truth)
                    model = KernelRidge(kernel="precomputed", alpha=0.1)
                    model.fit(
                        gram[train],
                        (truth[:, None] == classes).astype(float),
                        sample_weight=weights,
                    )
                    pred = classes[model.predict(gram).argmax(axis=1)]
                    log(pred, label, "shuffled" if shuffle else method, site, layer)

        for label, y in ys.items():
            log(np.full_like(y, np.bincount(y[train]).argmax()), label, "majority")
        log(ys["physical"], "observer", "recency")
        # Character unigrams avoid requiring a Mandarin word segmenter.
        bow = CountVectorizer(analyzer="char", dtype=np.float32).fit(
            table.text.iloc[train]
        )
        probe(bow.transform(table.text).toarray(), "bag_of_characters")
        # Treat Han characters as individual tokens and keep alphabetic words.
        words = CountVectorizer(
            token_pattern=r"[\u3400-\u9fff]|[^\W\d_\u3400-\u9fff]+", dtype=np.float32
        ).fit(table.text.iloc[train])
        probe(words.transform(table.text).toarray(), "bag_of_words")
        positions = [json.loads(p) for p in table.positions]
        for j, site in enumerate(sites):
            probe(
                np.array(
                    [[t, p[site]] for t, p in zip(table.tokens, positions)], dtype=float
                ),
                "length_position",
                site,
            )
            for i, layer in enumerate(layers):
                x = features[:, i, j].float().numpy()
                probe(x, "activation", site, layer)
                projection = rng.standard_normal((x.shape[1], 16), dtype=np.float32)
                probe(x @ projection, "random_projection", site, layer)

    for source in LANGUAGES:
        fit_source(source)
    return pd.DataFrame(records)


def heatmap(df, sites, template, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    subset = df[(df.method == "activation") & (df.template == template)].copy()
    subset["direction"] = subset.source + "→" + subset.target
    fig, axes = plt.subplots(
        len(LABELS),
        len(sites),
        figsize=(5 * len(sites), 15),
        layout="constrained",
        squeeze=False,
    )
    for i, label in enumerate(LABELS):
        for j, site in enumerate(sites):
            matrix = subset[(subset.label == label) & (subset.site == site)].pivot(
                index="direction", columns="layer", values="balanced_accuracy"
            )
            ax = axes[i, j]
            im = ax.imshow(
                matrix.to_numpy(), vmin=0, vmax=1, aspect="auto", cmap="viridis"
            )
            ax.set_xticks(range(len(matrix.columns)), matrix.columns)
            ax.set_yticks(range(len(matrix.index)), matrix.index)
            ax.set_title(f"{label} · {site}")
            ax.set_xlabel("Layer")
    fig.suptitle(f"Pilot balanced accuracy · explicit fit → {template} development")
    fig.colorbar(im, ax=axes)
    fig.savefig(path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--seed", type=int, default=30)
    args = parser.parse_args()
    output = args.run / "probe_metrics.parquet"
    if output.exists():
        raise FileExistsError(output)
    with threadpool_limits(limits=2):
        table, features, layers, sites = load_pilot(args.run)
        df = evaluate(table, features, layers, sites, args.seed)
    for template in ("explicit", "paraphrase"):
        heatmap(df, sites, template, args.run / f"probe_{template}.png")
    temp = output.with_suffix(".partial")
    df.to_parquet(temp, index=False)
    temp.replace(output)
    print(f"{len(df)} metrics written to {output}")


if __name__ == "__main__":
    main()
